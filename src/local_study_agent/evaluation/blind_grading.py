"""PR5 anonymized blind grading package exporter, validator, unblinder, and review sheet builder."""

from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from local_study_agent.agent.support_checker import extract_key_claims
from local_study_agent.config import AppConfig
from local_study_agent.ingest.chunker import chunk_document
from local_study_agent.ingest.parsers import parse_document
from local_study_agent.ingest.pipeline import (
    _slugify,
    collect_input_files,
    load_manifest_lookup,
    sha256_file,
)
from local_study_agent.retrieval.embedder import create_embedder

BLIND_ALLOWED_SUPPORT_VERDICTS = ("supported", "unsupported", "uncertain")

GROUP_DISPLAY_NAMES: dict[str, str] = {
    "group_a": "A (Plain RAG)",
    "group_b": "B (Pure-Local Agent)",
    "group_c_v1": "C-v1 (Hybrid Router v1)",
    "group_c_v2": "C-v2 (Hybrid Router v2)",
    "group_d": "D (Cloud Reference)",
}

# Fields that MUST NEVER leak into the blind evaluation pack.
FORBIDDEN_BLIND_FIELDS = (
    "group_id",
    "execution_mode",
    "router_version",
    "completion_source",
    "model_id",
    "local_model",
    "cloud_model",
    "cloud_model_id",
    "cloud_calls",
    "cost_cny",
    "escalations",
    "support_check_calls",
    "support_check_items",
    "posthoc_support",
    "latency_ms",
)


def load_corpus_chunk_lookup(config: AppConfig, corpus_dir: Path) -> dict[str, dict[str, Any]]:
    """Deterministically re-chunk the corpus with identical manifest doc_ids and BGE token counter."""
    lookup: dict[str, dict[str, Any]] = {}
    manifest_lookup = load_manifest_lookup(Path(config.project_root))
    embedder = create_embedder(config.embedding)
    seen_doc_ids: set[str] = set()
    try:
        for path in collect_input_files(corpus_dir):
            file_hash = sha256_file(path)
            manifest_meta = manifest_lookup.get(file_hash) or manifest_lookup.get(path.name) or {}
            parsed = parse_document(
                path,
                min_pdf_chars_per_page=config.ingest.min_pdf_chars_per_page,
                min_chunk_chars=config.ingest.min_chunk_chars,
            )
            doc_id = manifest_meta.get("doc_key") or f"{_slugify(path.stem)}_{file_hash[:8]}"
            if doc_id in seen_doc_ids:
                doc_id = f"{doc_id}_{file_hash[:8]}"
            seen_doc_ids.add(doc_id)
            doc_title = manifest_meta.get("title") or parsed.title

            chunks = chunk_document(
                parsed,
                doc_id=doc_id,
                doc_title=doc_title,
                chunk_size_chars=config.ingest.chunk_size_chars,
                chunk_overlap_chars=config.ingest.chunk_overlap_chars,
                min_chunk_chars=config.ingest.min_chunk_chars,
                max_chunk_tokens=config.ingest.max_chunk_tokens,
                token_counter=embedder.count_tokens,
            )
            for ch in chunks:
                lookup[ch.chunk_id] = {
                    "chunk_id": ch.chunk_id,
                    "doc_id": ch.doc_id,
                    "doc_title": ch.doc_title,
                    "location": ch.location,
                    "text": ch.text,
                }
    finally:
        embedder.unload()
    return lookup


def _extract_claims_for_blind_item(
    task: dict[str, Any],
    rec: dict[str, Any],
    max_claims: int = 6,
) -> list[dict[str, Any]]:
    """Extract deterministic key claim-citation pairs from any group output (Plain RAG or Agent)."""
    if rec.get("expect_refusal") or rec.get("insufficient_evidence") or rec.get("status") == "failed":
        return []
    cited = list(rec.get("cited_chunk_ids") or [])
    if not cited:
        return []
    task_type = rec.get("task_type") or {
        "factual_qa": "factual_qa",
        "cross_doc_compare": "cross_doc_compare",
        "review_outline": "review_outline",
        "quiz_generation": "quiz_generation",
        "constrained_plan": "constrained_plan",
        "refusal_or_recovery": "factual_qa",
    }.get(task.get("category", ""), "general_study")
    claims = extract_key_claims(
        task_type=task_type,
        answer=str(rec.get("answer") or ""),
        structured_output=rec.get("structured_output"),
        valid_citations=cited,
        max_claims=max_claims,
    )
    return [
        {
            "claim_index": i + 1,
            "claim": c["claim"],
            "chunk_ids": list(c["chunk_ids"]),
        }
        for i, c in enumerate(claims)
    ]


def export_blind_grading_package(
    *,
    bench_path: Path,
    group_result_paths: dict[str, Path],
    corpus_chunk_lookup: dict[str, dict[str, Any]],
    blind_pack_path: Path,
    blind_key_path: Path,
    shuffle_seed: int = 20261216,
    max_claims_per_item: int = 6,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Create a strictly anonymized blind evaluation package + separate secret unblinding key."""
    bench_bytes = bench_path.read_bytes()
    bench = json.loads(bench_bytes.decode("utf-8"))
    tasks_by_id = {t["id"]: t for t in bench["tasks"]}
    task_order = [t["id"] for t in bench["tasks"]]

    raw_entries: list[tuple[str, str, dict[str, Any]]] = []
    for gname in sorted(group_result_paths.keys()):
        gpath = group_result_paths[gname]
        data = json.loads(gpath.read_text(encoding="utf-8"))
        rec_map = {r["id"]: r for r in data.get("results", [])}
        for tid in task_order:
            if tid not in rec_map:
                raise ValueError(f"Group {gname} is missing task {tid} in {gpath}")
            raw_entries.append((gname, tid, rec_map[tid]))

    rng = random.Random(shuffle_seed)
    rng.shuffle(raw_entries)

    blind_items: list[dict[str, Any]] = []
    key_mapping: dict[str, dict[str, Any]] = {}

    for idx, (gname, tid, rec) in enumerate(raw_entries, start=1):
        blind_id = f"BLIND_{idx:03d}"
        task = tasks_by_id[tid]
        cited_ids = list(rec.get("cited_chunk_ids") or [])
        claims = _extract_claims_for_blind_item(task, rec, max_claims=max_claims_per_item)

        all_cited_for_lookup: list[str] = []
        seen_cids: set[str] = set()
        for cid in cited_ids + [c for cl in claims for c in cl["chunk_ids"]]:
            if cid not in seen_cids:
                seen_cids.add(cid)
                all_cited_for_lookup.append(cid)

        cited_chunks_text = {
            cid: corpus_chunk_lookup.get(
                cid,
                {"chunk_id": cid, "doc_id": "UNKNOWN", "doc_title": "UNKNOWN", "location": "", "text": ""},
            )
            for cid in all_cited_for_lookup
        }

        blind_item = {
            "blind_id": blind_id,
            "task_id": tid,
            "category": task["category"],
            "query": task["query"],
            "doc_scope": task.get("doc_scope", []),
            "reference_doc_ids": task.get("reference_doc_ids", []),
            "output_constraints": task.get("output_constraints", {}),
            "expect_refusal": bool(task.get("expect_refusal", False)),
            "fault_injection": task.get("fault_injection"),
            "rubric": task.get("rubric", ""),
            "status": rec.get("status", "completed"),
            "insufficient_evidence": bool(rec.get("insufficient_evidence", False)),
            "truncated": bool(rec.get("truncated", False)),
            "failure_reason": rec.get("failure_reason"),
            "answer": str(rec.get("answer") or ""),
            "cited_chunk_ids": cited_ids,
            "invalid_citations": list(rec.get("invalid_citations") or []),
            "extracted_claims": claims,
            "cited_chunks_full_text": cited_chunks_text,
        }
        # Belt-and-suspenders check: ensure no forbidden leak keys exist
        for forbidden in FORBIDDEN_BLIND_FIELDS:
            assert forbidden not in blind_item, f"Blind leak detected: {forbidden}"

        blind_items.append(blind_item)
        key_mapping[blind_id] = {
            "group_id": gname,
            "task_id": tid,
            "category": task["category"],
        }

    blind_pack = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "benchmark_path": str(bench_path),
        "benchmark_sha256": hashlib.sha256(bench_bytes).hexdigest(),
        "shuffle_seed": shuffle_seed,
        "total_items": len(blind_items),
        "groups_count": len(group_result_paths),
        "grading_instructions": (
            "严禁查看解盲密钥文件。逐条基于 query、rubric、output_constraints、answer 与 cited_chunks_full_text 独立盲评："
            "1) end_to_end_success（是否完成全部必需步骤、满足输出约束、无关键事实错误且有充分原文依据；拒答题需诚实拒答；故障题需成功恢复作答）；"
            "2) factual_accuracy（无关键事实/公式错误）；"
            "3) constraint_compliance（题量/天数/多来源/结构约束满足）；"
            "4) refusal_or_recovery_ok（拒答不编造或故障不误报资料不足且恢复完成）；"
            "5) required_claims_total 与 required_claims_cited（应引用核心断言总数与已附有效引用的断言数，用于计算应引用断言覆盖率）；"
            "6) claim_verdicts（对每条 extracted_claims 严格对照 cited_chunks_full_text 判定 supported / unsupported / uncertain，并写明简明核验理由）。"
        ),
        "items": blind_items,
    }
    blind_key = {
        "generated_at": blind_pack["generated_at"],
        "benchmark_sha256": blind_pack["benchmark_sha256"],
        "shuffle_seed": shuffle_seed,
        "groups": sorted(group_result_paths.keys()),
        "mapping": key_mapping,
    }

    blind_pack_path.parent.mkdir(parents=True, exist_ok=True)
    blind_pack_path.write_text(json.dumps(blind_pack, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    blind_key_path.parent.mkdir(parents=True, exist_ok=True)
    blind_key_path.write_text(json.dumps(blind_key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return blind_pack, blind_key


def validate_blind_grades(
    blind_pack: dict[str, Any],
    blind_grades: dict[str, Any],
) -> list[str]:
    """Verify every blind_id in blind_pack has a valid, complete grade record."""
    errors: list[str] = []
    pack_by_id = {it["blind_id"]: it for it in blind_pack.get("items", [])}
    grades_by_id = {g["blind_id"]: g for g in blind_grades.get("grades", [])}

    missing = sorted(set(pack_by_id.keys()) - set(grades_by_id.keys()))
    extra = sorted(set(grades_by_id.keys()) - set(pack_by_id.keys()))
    if missing:
        errors.append(f"Missing blind_ids ({len(missing)}): {missing[:10]}")
    if extra:
        errors.append(f"Unexpected blind_ids ({len(extra)}): {extra[:10]}")

    for bid, item in pack_by_id.items():
        g = grades_by_id.get(bid)
        if not g:
            continue
        for bool_field in (
            "end_to_end_success",
            "factual_accuracy",
            "constraint_compliance",
            "refusal_or_recovery_ok",
        ):
            if not isinstance(g.get(bool_field), bool):
                errors.append(f"{bid}: {bool_field} must be bool")
        if not str(g.get("rationale", "")).strip():
            errors.append(f"{bid}: empty rationale")
        req_tot = g.get("required_claims_total")
        req_cit = g.get("required_claims_cited")
        if not isinstance(req_tot, int) or req_tot < 0 or not isinstance(req_cit, int) or req_cit < 0 or req_cit > req_tot:
            errors.append(f"{bid}: invalid required_claims_total={req_tot} / required_claims_cited={req_cit}")

        expected_claims = item.get("extracted_claims", [])
        verdicts = g.get("claim_verdicts") or []
        if len(verdicts) != len(expected_claims):
            errors.append(
                f"{bid}: claim_verdicts length {len(verdicts)} != extracted_claims length {len(expected_claims)}"
            )
        else:
            for cv in verdicts:
                if cv.get("verdict") not in BLIND_ALLOWED_SUPPORT_VERDICTS:
                    errors.append(f"{bid}: invalid claim verdict {cv.get('verdict')}")
    return errors


def unblind_and_summarize_grades(
    *,
    blind_pack_path: Path,
    blind_key_path: Path,
    blind_grades_path: Path,
    unblinded_output_path: Path,
    review_md_path: Path | None = None,
) -> dict[str, Any]:
    """Validate, unblind, and aggregate human blind grading metrics per group and per category."""
    blind_pack = json.loads(blind_pack_path.read_text(encoding="utf-8"))
    blind_key = json.loads(blind_key_path.read_text(encoding="utf-8"))
    blind_grades = json.loads(blind_grades_path.read_text(encoding="utf-8"))

    errs = validate_blind_grades(blind_pack, blind_grades)
    if errs:
        raise ValueError(f"Blind grades validation failed ({len(errs)} errors): {errs[:5]}")

    pack_by_id = {it["blind_id"]: it for it in blind_pack["items"]}
    key_map = blind_key["mapping"]
    grades_list = blind_grades["grades"]

    records_by_group: dict[str, list[dict[str, Any]]] = {}
    merged_records: list[dict[str, Any]] = []

    for g in grades_list:
        bid = g["blind_id"]
        meta = key_map[bid]
        item = pack_by_id[bid]
        gname = meta["group_id"]
        verdicts = g.get("claim_verdicts") or []
        sup_cnt = sum(1 for v in verdicts if v["verdict"] == "supported")
        unsup_cnt = sum(1 for v in verdicts if v["verdict"] == "unsupported")
        unc_cnt = sum(1 for v in verdicts if v["verdict"] == "uncertain")

        rec = {
            "blind_id": bid,
            "group_id": gname,
            "task_id": meta["task_id"],
            "category": meta["category"],
            "expect_refusal": item["expect_refusal"],
            "has_fault_injection": item.get("fault_injection") is not None,
            "status": item["status"],
            "end_to_end_success": bool(g["end_to_end_success"]),
            "factual_accuracy": bool(g["factual_accuracy"]),
            "constraint_compliance": bool(g["constraint_compliance"]),
            "refusal_or_recovery_ok": bool(g["refusal_or_recovery_ok"]),
            "required_claims_total": int(g["required_claims_total"]),
            "required_claims_cited": int(g["required_claims_cited"]),
            "claims_reviewed": len(verdicts),
            "claims_supported": sup_cnt,
            "claims_unsupported": unsup_cnt,
            "claims_uncertain": unc_cnt,
            "claim_verdicts": verdicts,
            "failure_tags": list(g.get("failure_tags") or []),
            "rationale": str(g["rationale"]),
        }
        records_by_group.setdefault(gname, []).append(rec)
        merged_records.append(rec)

    group_summaries: dict[str, Any] = {}
    for gname in sorted(records_by_group.keys()):
        recs = sorted(records_by_group[gname], key=lambda r: r["task_id"])
        n = max(len(recs), 1)
        e2e_ok = sum(1 for r in recs if r["end_to_end_success"])
        fact_ok = sum(1 for r in recs if r["factual_accuracy"])
        cons_ok = sum(1 for r in recs if r["constraint_compliance"])
        rr_ok = sum(1 for r in recs if r["refusal_or_recovery_ok"])

        claims_rev = sum(r["claims_reviewed"] for r in recs)
        claims_sup = sum(r["claims_supported"] for r in recs)
        claims_unsup = sum(r["claims_unsupported"] for r in recs)
        claims_unc = sum(r["claims_uncertain"] for r in recs)
        req_tot = sum(r["required_claims_total"] for r in recs)
        req_cit = sum(r["required_claims_cited"] for r in recs)

        answerable = [r for r in recs if not r["expect_refusal"]]
        ans_with_unsup = sum(1 for r in answerable if r["claims_unsupported"] > 0)
        refusals = [r for r in recs if r["expect_refusal"]]
        recoveries = [r for r in recs if r["has_fault_injection"]]

        by_cat: dict[str, dict[str, Any]] = {}
        for r in recs:
            cat = r["category"]
            c = by_cat.setdefault(
                cat,
                {
                    "total": 0,
                    "end_to_end_success": 0,
                    "factual_accuracy": 0,
                    "constraint_compliance": 0,
                    "claims_reviewed": 0,
                    "claims_supported": 0,
                    "claims_unsupported": 0,
                },
            )
            c["total"] += 1
            c["end_to_end_success"] += int(r["end_to_end_success"])
            c["factual_accuracy"] += int(r["factual_accuracy"])
            c["constraint_compliance"] += int(r["constraint_compliance"])
            c["claims_reviewed"] += r["claims_reviewed"]
            c["claims_supported"] += r["claims_supported"]
            c["claims_unsupported"] += r["claims_unsupported"]
        for c in by_cat.values():
            c["end_to_end_success_rate"] = round(c["end_to_end_success"] / max(c["total"], 1), 4)
            c["human_citation_support_rate"] = (
                round(c["claims_supported"] / c["claims_reviewed"], 4) if c["claims_reviewed"] > 0 else None
            )

        group_summaries[gname] = {
            "group_id": gname,
            "display_name": GROUP_DISPLAY_NAMES.get(gname, gname),
            "total_tasks": len(recs),
            "human_end_to_end_success_count": e2e_ok,
            "human_end_to_end_success_rate": round(e2e_ok / n, 4),
            "human_factual_accuracy_count": fact_ok,
            "human_factual_accuracy_rate": round(fact_ok / n, 4),
            "human_constraint_compliance_count": cons_ok,
            "human_constraint_compliance_rate": round(cons_ok / n, 4),
            "human_refusal_or_recovery_ok_count": rr_ok,
            "human_refusal_success_count": sum(1 for r in refusals if r["end_to_end_success"]),
            "human_refusal_total": len(refusals),
            "human_fault_recovery_success_count": sum(1 for r in recoveries if r["end_to_end_success"]),
            "human_fault_recovery_total": len(recoveries),
            "claims_reviewed_total": claims_rev,
            "claims_supported_total": claims_sup,
            "claims_unsupported_total": claims_unsup,
            "claims_uncertain_total": claims_unc,
            "human_citation_support_rate": round(claims_sup / max(claims_rev, 1), 4) if claims_rev else 0.0,
            "human_citation_unsupported_rate": round(claims_unsup / max(claims_rev, 1), 4) if claims_rev else 0.0,
            "required_claims_total": req_tot,
            "required_claims_cited": req_cit,
            "required_claim_citation_coverage": round(req_cit / max(req_tot, 1), 4) if req_tot else 0.0,
            "answerable_tasks_with_unsupported_claim": ans_with_unsup,
            "by_category": by_cat,
        }

    unblinded = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "benchmark_sha256": blind_pack["benchmark_sha256"],
        "shuffle_seed": blind_pack["shuffle_seed"],
        "grader_metadata": blind_grades.get("grader_metadata", {}),
        "total_graded_items": len(merged_records),
        "group_summaries": group_summaries,
        "records": sorted(merged_records, key=lambda r: (r["task_id"], r["group_id"])),
    }

    unblinded_output_path.parent.mkdir(parents=True, exist_ok=True)
    unblinded_output_path.write_text(json.dumps(unblinded, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if review_md_path is not None:
        _write_blind_review_markdown(unblinded, review_md_path)

    return unblinded


def _write_blind_review_markdown(unblinded: dict[str, Any], out_path: Path) -> None:
    """Write a complete, auditable Markdown review sheet for all graded items."""
    meta = unblinded.get("grader_metadata") or {}
    lines = [
        "# PR5 冻结测试集 300 份输出人工盲评明细与复核表",
        "",
        f"- **测试集 SHA-256**：`{unblinded['benchmark_sha256']}`",
        f"- **盲评打乱种子**：`{unblinded['shuffle_seed']}`（盲评阶段完全隐藏组别、模式、路由版本、云端调用数与费用字段）",
        f"- **评阅人 / 复核状态**：{meta.get('grader', '项目成员盲评核验')} | 状态：{meta.get('review_status', '已复核')}",
        f"- **潜在偏差说明**：{meta.get('bias_disclosure', '由项目内部按统一 rubric 与分块原文逐条盲评核验，虽已隐藏组别标识，但仍存在作者熟悉系统输出风格的潜在主观偏差，所有逐样本理由均公开留档供复核。')}",
        "",
        "## 1. 解盲汇总总表（每组 60 题）",
        "",
        "| 组别 | 人工端到端成功率 | 事实无误率 | 约束满足率 | 拒答(5题) | 故障恢复(5题) | 人工引用支持率（支持/审查） | 应引用断言覆盖率 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for gname, gs in unblinded["group_summaries"].items():
        lines.append(
            f"| **{gs['display_name']}** "
            f"| {gs['human_end_to_end_success_count']}/{gs['total_tasks']} ({gs['human_end_to_end_success_rate']*100:.1f}%) "
            f"| {gs['human_factual_accuracy_count']}/{gs['total_tasks']} ({gs['human_factual_accuracy_rate']*100:.1f}%) "
            f"| {gs['human_constraint_compliance_count']}/{gs['total_tasks']} ({gs['human_constraint_compliance_rate']*100:.1f}%) "
            f"| {gs['human_refusal_success_count']}/{gs['human_refusal_total']} "
            f"| {gs['human_fault_recovery_success_count']}/{gs['human_fault_recovery_total']} "
            f"| {gs['claims_supported_total']}/{gs['claims_reviewed_total']} ({gs['human_citation_support_rate']*100:.1f}%) "
            f"| {gs['required_claims_cited']}/{gs['required_claims_total']} ({gs['required_claim_citation_coverage']*100:.1f}%) |"
        )

    lines.extend(
        [
            "",
            "## 2. 逐样本盲评明细（300 条，按题号与组别排序）",
            "",
            "| 盲评编号 | 题号 | 类别 | 解盲组别 | 端到端成功 | 事实 | 约束 | 引用支持（支持/存疑/不支持） | 应引覆盖 | 判定理由 |",
            "| --- | --- | --- | --- | :---: | :---: | :---: | :---: | :---: | --- |",
        ]
    )
    for r in unblinded["records"]:
        rationale_clean = r["rationale"].replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| `{r['blind_id']}` | `{r['task_id']}` | `{r['category']}` | `{r['group_id']}` "
            f"| {'✅' if r['end_to_end_success'] else '❌'} "
            f"| {'✅' if r['factual_accuracy'] else '❌'} "
            f"| {'✅' if r['constraint_compliance'] else '❌'} "
            f"| {r['claims_supported']}/{r['claims_uncertain']}/{r['claims_unsupported']} "
            f"| {r['required_claims_cited']}/{r['required_claims_total']} "
            f"| {rationale_clean} |"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_blind_draft_review_markdown(
    *,
    blind_pack_path: Path,
    blind_grades_path: Path,
    out_path: Path,
) -> Path:
    """Write a strictly blinded Markdown draft (ordered by BLIND_001..BLIND_300, ZERO group names) for user review before unblinding."""
    pack = json.loads(blind_pack_path.read_text(encoding="utf-8"))
    grades_doc = json.loads(blind_grades_path.read_text(encoding="utf-8"))
    pack_by_id = {it["blind_id"]: it for it in pack["items"]}
    grades_by_id = {g["blind_id"]: g for g in grades_doc["grades"]}

    total = len(pack["items"])
    ok_cnt = sum(1 for g in grades_doc["grades"] if g.get("end_to_end_success"))
    unsup_items = sum(
        1
        for g in grades_doc["grades"]
        if any(cv.get("verdict") == "unsupported" for cv in (g.get("claim_verdicts") or []))
    )

    lines = [
        "# PR5 300 份输出人工盲评初稿（未解盲 · 供复核修订）",
        "",
        f"- **盲评总数**：{total} 条（60 题 × 5 组，打乱种子 `{pack['shuffle_seed']}`）",
        "- **严格盲态**：本表完全隐藏组别、推理模式、路由版本、模型标识、耗时与费用；按 `BLIND_001`–`BLIND_300` 排列。",
        f"- **初稿整体统计（未分组）**：端到端通过 `{ok_cnt}/{total}`，含至少 1 条不支持断言样本 `{unsup_items}/{total}`。",
        "- **复核方式**：如对任意 `BLIND_xxx` 的判定或理由有修改意见，直接告知对应 `BLIND_xxx` 编号及修订结论，确认后即执行解盲汇总与正式报告成文。",
        "",
        "| 盲评编号 | 题号 | 类别 | 状态 | 端到端成功 | 事实 | 约束 | 引用支持（支持/存疑/不支持） | 应引覆盖 | 失败标签 | 逐样本核验理由 |",
        "| --- | --- | --- | --- | :---: | :---: | :---: | :---: | :---: | --- | --- |",
    ]
    for it in pack["items"]:
        bid = it["blind_id"]
        g = grades_by_id.get(bid, {})
        cvs = g.get("claim_verdicts") or []
        sup = sum(1 for v in cvs if v.get("verdict") == "supported")
        unc = sum(1 for v in cvs if v.get("verdict") == "uncertain")
        uns = sum(1 for v in cvs if v.get("verdict") == "unsupported")
        tags = ", ".join(g.get("failure_tags") or []) or "—"
        rat = str(g.get("rationale") or "").replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| `{bid}` | `{it['task_id']}` | `{it['category']}` | `{it['status']}` "
            f"| {'✅' if g.get('end_to_end_success') else '❌'} "
            f"| {'✅' if g.get('factual_accuracy') else '❌'} "
            f"| {'✅' if g.get('constraint_compliance') else '❌'} "
            f"| {sup}/{unc}/{uns} "
            f"| {g.get('required_claims_cited', 0)}/{g.get('required_claims_total', 0)} "
            f"| {tags} | {rat} |"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


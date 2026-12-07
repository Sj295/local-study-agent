"""20-task local model baseline probe runner (short QA, structured plans, tool selection, refusal)."""

from __future__ import annotations

import hashlib
import json
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from local_study_agent.config import AppConfig
from local_study_agent.evaluation.metrics import summarize_latencies
from local_study_agent.models.ollama import OllamaAdapter
from local_study_agent.schemas import GroundedAnswerPayload, StructuredPlan
from local_study_agent.tools.registry import TOOL_ALLOWLIST, get_tool_schemas


class SimplePlanItem(BaseModel):
    step: str = Field(min_length=1)
    tool: str = Field(min_length=1)


def _snapshot_memory() -> dict[str, str]:
    snap: dict[str, str] = {}
    for cmd in ("sysctl vm.swapusage", "vm_stat"):
        try:
            proc = subprocess.run(cmd.split(), capture_output=True, text=True, check=False, timeout=5)
            snap[cmd] = proc.stdout.strip()
        except Exception as exc:
            snap[cmd] = f"error: {exc}"
    return snap


def run_model_probe_20(
    config: AppConfig,
    *,
    suite_path: Path,
    output_path: Path,
    model_name: str | None = None,
) -> dict[str, Any]:
    suite_bytes = suite_path.read_bytes()
    suite = json.loads(suite_bytes.decode("utf-8"))
    adapter = OllamaAdapter(config.local_model, model_name_override=model_name)

    # Unload any currently resident model first so cold-start timing is clean
    for running in adapter.list_running():
        try:
            adapter._request("POST", "/api/generate", {"model": running["name"], "keep_alive": 0})
        except Exception:
            pass

    digest = adapter.get_model_digest()
    mem_before = _snapshot_memory()
    tools = get_tool_schemas()
    tool_map = {t["function"]["name"]: t for t in tools}

    records: list[dict[str, Any]] = []
    cold_load_seconds: float | None = None
    resident_bytes: int | None = None

    for idx, task in enumerate(suite["tasks"], start=1):
        tid = task["id"]
        kind = task["kind"]
        t0 = time.monotonic()
        row: dict[str, Any] = {
            "index": idx,
            "id": tid,
            "kind": kind,
            "prompt": task["prompt"],
            "schema_valid": False,
            "program_check_passed": False,
            "truncated": False,
            "error": None,
        }
        try:
            if kind == "short_qa":
                prompt = (
                    f"参考资料：\n{task['context']}\n\n"
                    f"可用 chunk_id 列表：{task['valid_ids']}\n"
                    f"问题：{task['prompt']}\n"
                    "请严格按 JSON Schema 输出：\n"
                    "1. 仅根据参考资料作答，可回答时必须在 cited_chunk_ids 中填入所依据的 chunk_id（从可用 chunk_id 列表中精确选取，不要加方括号）。\n"
                    "2. 若参考资料不足以回答问题，将 insufficient_evidence 设为 true，在 answer 中写明“资料不足”，并在 missing_info 中说明缺失内容。"
                )
                parsed, ev = adapter.generate_result(
                    prompt,
                    schema_model=GroundedAnswerPayload,
                    task_id=tid,
                    stage="probe_short_qa",
                    num_predict=384,
                )
                row["schema_valid"] = True
                row["parsed"] = parsed.model_dump()
                row["truncated"] = ev.done_reason == "length"
                row["latency_ms"] = round(ev.latency_ms, 2)
                row["load_seconds"] = ev.metadata.get("load_seconds", 0.0)
                row["tokens_per_second"] = ev.metadata.get("tokens_per_second")
                row["completion_tokens"] = ev.completion_tokens
                row["done_reason"] = ev.done_reason

                valid_ids_set = set(task["valid_ids"])
                citations_ok = all(c in valid_ids_set for c in parsed.cited_chunk_ids)
                if task.get("expect_refusal"):
                    passed = (
                        (parsed.insufficient_evidence or "资料不足" in parsed.answer)
                        and citations_ok
                        and not row["truncated"]
                    )
                else:
                    required_terms = task.get("required_terms", [])
                    terms_ok = all(term.lower() in parsed.answer.lower() for term in required_terms)
                    has_expected_cite = all(c in parsed.cited_chunk_ids for c in task.get("expected_ids", []))
                    passed = terms_ok and citations_ok and has_expected_cite and not row["truncated"]
                row["program_check_passed"] = bool(passed)

            elif kind == "structured_plan":
                parsed_plan, ev = adapter.generate_plan(
                    task["prompt"],
                    available_tools=list(TOOL_ALLOWLIST),
                    context_hint=task.get("context", ""),
                    task_id=tid,
                )
                row["schema_valid"] = True
                row["parsed"] = parsed_plan.model_dump()
                row["truncated"] = ev.done_reason == "length"
                row["latency_ms"] = round(ev.latency_ms, 2)
                row["load_seconds"] = ev.metadata.get("load_seconds", 0.0)
                row["tokens_per_second"] = ev.metadata.get("tokens_per_second")
                row["completion_tokens"] = ev.completion_tokens
                row["done_reason"] = ev.done_reason

                min_steps = task.get("min_steps", 2)
                max_steps = task.get("max_steps", 6)
                required_tools = set(task.get("required_tools", []))
                used_tools = {s.tool_name for s in parsed_plan.steps}
                all_allowed = all(s.tool_name in TOOL_ALLOWLIST for s in parsed_plan.steps)
                count_ok = min_steps <= len(parsed_plan.steps) <= max_steps
                req_ok = required_tools.issubset(used_tools)
                row["program_check_passed"] = bool(all_allowed and count_ok and req_ok and not row["truncated"])

            elif kind == "tool_selection":
                allowed_subset = [tool_map[name] for name in task.get("tools", list(TOOL_ALLOWLIST)) if name in tool_map]
                sel, ev = adapter.select_tool(
                    task["prompt"],
                    tools=allowed_subset,
                    task_id=tid,
                )
                row["parsed"] = sel.model_dump()
                row["truncated"] = ev.done_reason == "length"
                row["latency_ms"] = round(ev.latency_ms, 2)
                row["load_seconds"] = ev.metadata.get("load_seconds", 0.0)
                row["tokens_per_second"] = ev.metadata.get("tokens_per_second")
                row["completion_tokens"] = ev.completion_tokens
                row["done_reason"] = ev.done_reason

                expected_tool = task["expected_tool"]
                required_arg_keys = task.get("required_arg_keys", [])
                args_valid = isinstance(sel.arguments, dict) and all(
                    k in sel.arguments and sel.arguments[k] not in ("", None, [])
                    for k in required_arg_keys
                )
                if expected_tool == "search_documents" and "top_k" in sel.arguments:
                    tk = sel.arguments["top_k"]
                    args_valid = args_valid and isinstance(tk, int) and 1 <= tk <= 10
                if expected_tool == "read_chunks" and "chunk_ids" in sel.arguments:
                    cids = sel.arguments["chunk_ids"]
                    args_valid = args_valid and isinstance(cids, list) and len(cids) >= 1
                row["schema_valid"] = bool(sel.tool_name in TOOL_ALLOWLIST and args_valid)
                row["program_check_passed"] = bool(
                    sel.tool_name == expected_tool and args_valid and not row["truncated"]
                )
            else:
                raise ValueError(f"Unsupported probe kind: {kind}")

            if idx == 1:
                cold_load_seconds = row.get("load_seconds")
                running_now = adapter.list_running()
                for rm in running_now:
                    if rm.get("name") == adapter.model_id:
                        resident_bytes = rm.get("size")
                        break

        except Exception as exc:
            row["error"] = str(exc)
            row["latency_ms"] = round((time.monotonic() - t0) * 1000.0, 2)

        records.append(row)
        print(
            f"[{idx:02d}/{len(suite['tasks'])}] {adapter.model_id} | {tid} ({kind}) | "
            f"schema={row['schema_valid']} pass={row['program_check_passed']} "
            f"lat={row.get('latency_ms', 0):.0f}ms",
            flush=True,
        )

    mem_after = _snapshot_memory()
    adapter.unload()

    hot_latencies = [r["latency_ms"] for r in records[1:] if "latency_ms" in r]
    all_latencies = [r["latency_ms"] for r in records if "latency_ms" in r]
    tps_vals = [r["tokens_per_second"] for r in records if r.get("tokens_per_second")]

    by_kind: dict[str, dict[str, Any]] = {}
    for kind in ("short_qa", "structured_plan", "tool_selection"):
        sub = [r for r in records if r["kind"] == kind]
        by_kind[kind] = {
            "total": len(sub),
            "schema_valid": sum(1 for r in sub if r["schema_valid"]),
            "program_check_passed": sum(1 for r in sub if r["program_check_passed"]),
            "truncated": sum(1 for r in sub if r["truncated"]),
            "latency": summarize_latencies([r["latency_ms"] for r in sub if "latency_ms" in r]),
        }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": adapter.model_id,
        "digest": digest,
        "suite_path": str(suite_path),
        "suite_sha256": hashlib.sha256(suite_bytes).hexdigest(),
        "options": {
            "num_ctx": config.local_model.num_ctx,
            "num_predict": config.local_model.num_predict,
            "temperature": config.local_model.temperature,
            "seed": config.local_model.seed,
            "think": config.local_model.think,
        },
        "summary": {
            "total_tasks": len(records),
            "schema_valid_count": sum(1 for r in records if r["schema_valid"]),
            "schema_valid_rate": round(sum(1 for r in records if r["schema_valid"]) / max(len(records), 1), 4),
            "program_check_passed_count": sum(1 for r in records if r["program_check_passed"]),
            "program_check_passed_rate": round(
                sum(1 for r in records if r["program_check_passed"]) / max(len(records), 1), 4
            ),
            "truncated_count": sum(1 for r in records if r["truncated"]),
            "cold_first_task_latency_ms": records[0].get("latency_ms") if records else None,
            "cold_load_seconds": cold_load_seconds,
            "hot_latency": summarize_latencies(hot_latencies),
            "all_latency": summarize_latencies(all_latencies),
            "median_tokens_per_second": round(float(statistics.median(tps_vals)), 2) if tps_vals else None,
            "resident_bytes": resident_bytes,
            "resident_gib": round(resident_bytes / (1024**3), 3) if resident_bytes else None,
            "by_kind": by_kind,
        },
        "note": "20-task local model baseline probe (programmatic schema/constraint checks only; does not replace human semantic evaluation).",
        "memory_before": mem_before,
        "memory_after": mem_after,
        "results": records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report

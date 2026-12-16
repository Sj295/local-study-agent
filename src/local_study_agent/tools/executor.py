"""Restricted tool execution, strict argument validation, fault injection, and safe Markdown export."""

from __future__ import annotations

import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from local_study_agent.retrieval.retriever import Retriever
from local_study_agent.schemas import (
    Chunk,
    Evidence,
    ExportArtifact,
    Step,
    SupportCheckReport,
    ToolExecutionResult,
    ValidationReport,
)
from local_study_agent.tools.registry import TOOL_ALLOWLIST

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,119}$")


class PathTraversalError(ValueError):
    """Raised when an export target attempts to escape the dedicated export directory."""


class FaultInjectionRule(BaseModel):
    """Deterministic tool fault injection rule for reproducible error-recovery tests."""

    tool: str = Field(min_length=1)
    fail_times: int = Field(default=1, ge=1, le=10)
    error_type: Literal["transient_timeout", "transient_io_error", "permanent_error"] = "transient_timeout"
    message: str = ""


class FaultInjector:
    """Stateful deterministic fault injector keyed by tool invocation count."""

    def __init__(self, rules: list[FaultInjectionRule] | None = None) -> None:
        self._rules: dict[str, FaultInjectionRule] = {r.tool: r for r in (rules or [])}
        self._call_counts: dict[str, int] = {}
        self.triggered_events: list[dict[str, Any]] = []

    @classmethod
    def from_spec(cls, spec: dict[str, Any] | list[dict[str, Any]] | None) -> "FaultInjector":
        if not spec:
            return cls([])
        if isinstance(spec, dict):
            return cls([FaultInjectionRule.model_validate(spec)])
        return cls([FaultInjectionRule.model_validate(item) for item in spec])

    def check_and_consume(self, tool_name: str) -> tuple[bool, bool, str]:
        """Return (should_fail, retryable, error_message)."""
        count = self._call_counts.get(tool_name, 0) + 1
        self._call_counts[tool_name] = count
        rule = self._rules.get(tool_name)
        if rule is None or count > rule.fail_times:
            return False, False, ""

        retryable = rule.error_type in {"transient_timeout", "transient_io_error"}
        default_msg = {
            "transient_timeout": f"注入瞬时故障：工具 {tool_name} 第 {count} 次调用超时（transient_timeout）",
            "transient_io_error": f"注入瞬时故障：工具 {tool_name} 第 {count} 次调用发生临时 I/O 错误（transient_io_error）",
            "permanent_error": f"注入永久故障：工具 {tool_name} 不可用（permanent_error）",
        }[rule.error_type]
        msg = rule.message or default_msg
        self.triggered_events.append(
            {
                "tool": tool_name,
                "call_number": count,
                "error_type": rule.error_type,
                "retryable": retryable,
                "message": msg,
            }
        )
        return True, retryable, msg


# --- Strict Tool Argument Schemas ---


class SearchDocumentsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=500)
    doc_ids: list[str] | None = None
    top_k: int = Field(default=5, ge=1, le=10)

    @field_validator("query", mode="before")
    @classmethod
    def _validate_query(cls, v: Any) -> str:
        if not isinstance(v, str):
            raise ValueError("query 必须为非空字符串")
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("query 不能为空白字符串")
        return cleaned

    @field_validator("top_k", mode="before")
    @classmethod
    def _validate_top_k(cls, v: Any) -> int:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError("top_k 必须为 1 到 10 之间的整数")
        return v

    @field_validator("doc_ids", mode="before")
    @classmethod
    def _validate_doc_ids(cls, v: Any) -> list[str] | None:
        if v is None:
            return None
        if not isinstance(v, list):
            raise ValueError("doc_ids 必须为字符串列表")
        cleaned: list[str] = []
        for item in v:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("doc_ids 中的每一项都必须为非空字符串")
            cleaned.append(item.strip())
        return cleaned


class ReadChunksArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_ids: list[str] = Field(min_length=1, max_length=16)

    @field_validator("chunk_ids", mode="before")
    @classmethod
    def _validate_chunk_ids(cls, v: Any) -> list[str]:
        if not isinstance(v, list) or not v:
            raise ValueError("chunk_ids 必须为非空字符串列表")
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in v:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("chunk_ids 中的元素必须为非空字符串")
            cid = item.strip().strip("[]")
            if cid and cid not in seen:
                seen.add(cid)
                cleaned.append(cid)
        if not cleaned:
            raise ValueError("chunk_ids 不能为空")
        return cleaned


class ValidateResultArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str = Field(default="")
    cited_chunk_ids: list[str] = Field(default_factory=list)
    available_chunk_ids: list[str] = Field(default_factory=list)
    chunk_doc_map: dict[str, str] = Field(default_factory=dict)
    insufficient_evidence: bool = False
    truncated: bool = False
    task_type: str = "general_study"
    require_citations: bool = True
    expected_count: int | None = Field(default=None, ge=1, le=50)
    expected_days: int | None = Field(default=None, ge=1, le=30)
    min_sources: int = Field(default=1, ge=1, le=10)
    structured_output: dict[str, Any] | None = None


class CheckSupportClaimSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: str = Field(min_length=1, max_length=2000)
    chunk_ids: list[str] = Field(min_length=1, max_length=12)

    @field_validator("claim", mode="before")
    @classmethod
    def _validate_claim(cls, v: Any) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("claim 必须为非空字符串")
        return v.strip()

    @field_validator("chunk_ids", mode="before")
    @classmethod
    def _validate_chunk_ids(cls, v: Any) -> list[str]:
        if not isinstance(v, list) or not v:
            raise ValueError("chunk_ids 必须为非空字符串列表")
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in v:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("chunk_ids 中的元素必须为非空字符串")
            cid = item.strip().strip("[]").strip()
            if cid and cid not in seen:
                seen.add(cid)
                cleaned.append(cid)
        if not cleaned:
            raise ValueError("chunk_ids 不能为空")
        return cleaned


class CheckSupportArgs(BaseModel):
    """Accepts either single (claim, chunk_ids) or batch claims=[{claim, chunk_ids}, ...]."""

    model_config = ConfigDict(extra="forbid")

    claim: str | None = Field(default=None, max_length=2000)
    chunk_ids: list[str] | None = Field(default=None, max_length=12)
    claims: list[CheckSupportClaimSpec] | None = Field(default=None, max_length=8)

    def resolved_specs(self) -> list[CheckSupportClaimSpec]:
        if self.claims:
            return list(self.claims)
        if self.claim and self.chunk_ids:
            return [CheckSupportClaimSpec(claim=self.claim, chunk_ids=self.chunk_ids)]
        raise ValueError("check_support 需要提供 (claim, chunk_ids) 或非空 claims 列表")


class ExportMarkdownArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(min_length=1, max_length=120)
    content: str = Field(min_length=1)
    filename: str | None = Field(default=None, max_length=120)

    @field_validator("task_id", mode="before")
    @classmethod
    def _validate_task_id(cls, v: Any) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("task_id 必须为非空字符串")
        return v.strip()

    @field_validator("content", mode="before")
    @classmethod
    def _validate_content(cls, v: Any) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("content 不能为空")
        return v


def resolve_safe_export_path(
    export_dir: Path,
    task_id: str,
    filename: str | None = None,
) -> Path:
    """Resolve an export file path strictly inside export_dir, rejecting any traversal."""
    base = export_dir.resolve()
    raw_name = filename if filename is not None else f"{task_id}.md"
    candidate_str = raw_name.strip()

    if not candidate_str:
        raise PathTraversalError("导出文件名不能为空")
    if "\x00" in candidate_str:
        raise PathTraversalError("导出路径包含非法空字节")
    if candidate_str.startswith(("/", "\\", "~")) or ":" in candidate_str:
        raise PathTraversalError(f"禁止使用绝对路径或驱动器路径导出：{candidate_str}")
    if ".." in candidate_str or "/" in candidate_str or "\\" in candidate_str:
        raise PathTraversalError(f"检测到路径越界或目录分隔符，已拦截导出：{candidate_str}")
    if not candidate_str.endswith(".md"):
        candidate_str = f"{candidate_str}.md"
    if not _SAFE_ID_RE.match(candidate_str):
        raise PathTraversalError(f"导出文件名包含非法字符：{candidate_str}")

    resolved = (base / candidate_str).resolve()
    if not resolved.is_relative_to(base) or resolved == base:
        raise PathTraversalError(f"目标路径越出允许输出目录 {base}：{resolved}")
    return resolved


def clean_citation_id(raw_id: str) -> str:
    return raw_id.strip().strip("[]").strip()


def validate_agent_output(args: ValidateResultArgs) -> ValidationReport:
    """Validate structure, counts, truncation, and citation resolution."""
    available_set = set(args.available_chunk_ids)
    available_docs = {args.chunk_doc_map[cid] for cid in available_set if cid in args.chunk_doc_map}

    # Collect all cited IDs from top-level and structured sections/items
    raw_cites: list[str] = list(args.cited_chunk_ids)
    structured = args.structured_output or {}
    for list_key in ("items", "days", "dimensions", "sections"):
        entries = structured.get(list_key)
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, dict):
                    cids = entry.get("cited_chunk_ids")
                    if isinstance(cids, list):
                        raw_cites.extend(str(x) for x in cids)

    valid_citations: list[str] = []
    invalid_citations: list[str] = []
    seen: set[str] = set()
    for raw_cid in raw_cites:
        cid = clean_citation_id(str(raw_cid))
        if not cid or cid in seen:
            continue
        seen.add(cid)
        if cid in available_set:
            valid_citations.append(cid)
        else:
            invalid_citations.append(cid)

    cited_doc_ids = sorted(
        {args.chunk_doc_map[cid] for cid in valid_citations if cid in args.chunk_doc_map}
    )

    issues: list[str] = []
    item_count: int | None = None
    day_count: int | None = None

    if args.truncated:
        issues.append("输出达到长度上限被截断（done_reason=length），需要精简表述以完整输出。")

    if invalid_citations:
        issues.append(
            f"存在无法解析的无效引用 ID：{invalid_citations}，只能从已检索分块 ID 列表中选取。"
        )

    if args.insufficient_evidence:
        if "资料不足" not in args.answer and not str(structured.get("missing_info", "")).strip():
            issues.append("标记为资料不足时，回答需明确说明“资料不足”及缺失信息。")
        return ValidationReport(
            passed=len(issues) == 0,
            valid_citations=valid_citations,
            invalid_citations=invalid_citations,
            cited_doc_ids=cited_doc_ids,
            issues=issues,
        )

    if not args.answer.strip():
        issues.append("回答内容为空。")

    if args.require_citations and len(valid_citations) == 0:
        issues.append("缺少有效来源引用（cited_chunk_ids 为空），请至少标注一个已检索 chunk_id。")

    if args.min_sources > 1 and len(available_docs) >= args.min_sources:
        if len(cited_doc_ids) < args.min_sources:
            issues.append(
                f"跨文档来源不足：要求至少引用 {args.min_sources} 份不同讲义，"
                f"当前仅引用 {len(cited_doc_ids)} 份（{cited_doc_ids}）。"
            )

    if args.task_type == "quiz_generation":
        items = structured.get("items")
        if not isinstance(items, list) or len(items) == 0:
            issues.append("练习题生成缺少结构化题目列表（items）。")
        else:
            item_count = len(items)
            if args.expected_count is not None and item_count != args.expected_count:
                issues.append(
                    f"题目数量不符：要求 {args.expected_count} 道练习题，实际生成 {item_count} 道。"
                )
            for idx, item in enumerate(items, start=1):
                if not isinstance(item, dict):
                    issues.append(f"第 {idx} 题结构无效。")
                    continue
                if not str(item.get("question", "")).strip():
                    issues.append(f"第 {idx} 题缺少题干。")
                if not str(item.get("answer", "")).strip():
                    issues.append(f"第 {idx} 题缺少答案。")
                if not str(item.get("explanation", "")).strip():
                    issues.append(f"第 {idx} 题缺少解析。")
                item_cites = [
                    clean_citation_id(str(c))
                    for c in (item.get("cited_chunk_ids") or [])
                    if clean_citation_id(str(c)) in available_set
                ]
                if args.require_citations and not item_cites:
                    issues.append(f"第 {idx} 题缺少有效引用 chunk_id。")

    elif args.task_type == "constrained_plan":
        days = structured.get("days")
        if not isinstance(days, list) or len(days) == 0:
            issues.append("学习计划缺少结构化每日安排（days）。")
        else:
            day_count = len(days)
            if args.expected_days is not None and day_count != args.expected_days:
                issues.append(
                    f"计划天数不符：要求 {args.expected_days} 天计划，实际生成 {day_count} 天。"
                )
            for idx, day in enumerate(days, start=1):
                if not isinstance(day, dict):
                    issues.append(f"第 {idx} 天结构无效。")
                    continue
                if not str(day.get("topic", "")).strip():
                    issues.append(f"第 {idx} 天缺少学习主题。")
                tasks_list = day.get("self_check_tasks")
                if not isinstance(tasks_list, list) or not any(str(t).strip() for t in tasks_list):
                    issues.append(f"第 {idx} 天缺少自测任务。")
                day_cites = [
                    clean_citation_id(str(c))
                    for c in (day.get("cited_chunk_ids") or [])
                    if clean_citation_id(str(c)) in available_set
                ]
                if args.require_citations and not day_cites:
                    issues.append(f"第 {idx} 天缺少有效引用 chunk_id。")

    elif args.task_type == "cross_doc_compare":
        dims = structured.get("dimensions")
        if not isinstance(dims, list) or len(dims) == 0:
            issues.append("跨文档比较缺少结构化对比维度（dimensions）。")

    elif args.task_type == "review_outline":
        sections = structured.get("sections")
        if not isinstance(sections, list) or len(sections) == 0:
            issues.append("复习提纲缺少结构化章节要点（sections）。")
        else:
            item_count = len(sections)
            if args.expected_count is not None and item_count < args.expected_count:
                total_points = sum(
                    len(s.get("key_points") or []) for s in sections if isinstance(s, dict)
                )
                if total_points < args.expected_count:
                    issues.append(
                        f"提纲条目不足：要求至少 {args.expected_count} 条，当前章节 {item_count} 个、要点 {total_points} 条。"
                    )

    return ValidationReport(
        passed=len(issues) == 0,
        valid_citations=valid_citations,
        invalid_citations=invalid_citations,
        cited_doc_ids=cited_doc_ids,
        issues=issues,
        item_count=item_count,
        day_count=day_count,
    )


def build_export_markdown(
    *,
    task_id: str,
    query: str,
    task_type: str,
    status: str,
    model_id: str,
    answer: str,
    evidence: list[Evidence],
    steps: list[Step],
    latency_ms: float,
    model_calls: int,
    local_model_calls: int | None = None,
    cloud_calls: int = 0,
    cost_cny: float = 0.0,
    cost_unknown: bool = False,
    execution_mode: str = "local",
    completion_source: str = "local_only",
    cloud_model_id: str = "",
    price_date: str = "",
    router_version: str = "v1",
    escalation_summary: str = "",
    support_summary: str = "",
) -> str:
    """Render a self-contained Markdown deliverable with task metadata, steps, and citations."""
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    mode_labels = {
        "local": "完全本地（纯本地 Agent · 对照组 B）",
        "hybrid": f"本地优先 + 预算约束云端协同（路由 {router_version} · 对照组 C）",
        "cloud": "云端参照 Agent（对照组 D）",
    }
    source_labels = {
        "local_only": "本地独立完成",
        "cloud_escalated": "云端升级完成",
        "cloud_only": "纯云端完成",
        "none": "未完成",
    }
    local_calls_val = (model_calls - cloud_calls) if local_model_calls is None else local_model_calls
    cost_display = "费用未知（价格未配置）" if cost_unknown else f"¥{cost_cny:.4f}"
    if price_date and cloud_calls > 0:
        cost_display += f"（价格表日期：{price_date}）"
    model_display = f"`{model_id}`"
    if cloud_model_id and cloud_model_id != model_id and cloud_calls > 0:
        model_display = f"`{model_id}` + 云端 `{cloud_model_id}`"

    lines = [
        f"# LocalStudyAgent 学习任务成果（{task_id}）",
        "",
        "## 任务元数据",
        "",
        "| 字段 | 值 |",
        "| --- | --- |",
        f"| 任务 ID | `{task_id}` |",
        f"| 任务类型 | `{task_type}` |",
        f"| 任务状态 | `{status}`（{source_labels.get(completion_source, completion_source)}） |",
        f"| 推理模式 | {mode_labels.get(execution_mode, execution_mode)} |",
        f"| 模型标识 | {model_display} |",
        f"| 本地模型调用 / 云端调用 | {local_calls_val} / {cloud_calls}（总计 {model_calls}） |",
        f"| 总耗时 / 云端费用 | {latency_ms:.0f} ms / {cost_display} |",
        f"| 生成时间 | {now_iso} |",
    ]
    if escalation_summary:
        lines.append(f"| 云端升级说明 | {escalation_summary} |")
    if support_summary:
        lines.append(f"| 引用支持性校验 | {support_summary} |")
    lines.extend(
        [
            "",
            "## 用户目标",
            "",
            f"> {query}",
            "",
            "## 执行结果",
            "",
            answer.strip(),
            "",
        ]
    )

    if evidence:
        lines.extend(["## 可定位参考来源", ""])
        for idx, ev in enumerate(evidence, start=1):
            snippet = ev.quote.replace("\n", " ").strip()[:240]
            lines.append(
                f"{idx}. **`[{ev.chunk_id}]`** {ev.doc_title} · {ev.location}（相似度 `{ev.score:.3f}`）"
            )
            lines.append(f"   > {snippet}")
        lines.append("")

    if steps:
        lines.extend(
            [
                "## 工具执行记录",
                "",
                "| 步骤 | 工具 | 状态 | 摘要 |",
                "| ---: | --- | --- | --- |",
            ]
        )
        for s in steps:
            summary = (s.result_summary or s.error or "").replace("|", "\\|").replace("\n", " ")[:120]
            lines.append(f"| {s.step_index} | `{s.tool_name}` | `{s.status}` | {summary} |")
        lines.append("")

    return "\n".join(lines)


class ToolExecutor:
    """Allowlisted restricted tool executor with strict schema checking and fault injection."""

    def __init__(
        self,
        *,
        retriever: Retriever,
        export_dir: Path,
        fault_injector: FaultInjector | None = None,
        support_evaluator: Callable[
            [list[tuple[str, list[str], list[Chunk]]], str],
            tuple[SupportCheckReport, list[Any]],
        ]
        | None = None,
    ) -> None:
        self.retriever = retriever
        self.export_dir = Path(export_dir).resolve()
        self.fault_injector = fault_injector or FaultInjector()
        self.support_evaluator = support_evaluator

    def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        task_id: str = "",
        log_retrieval_event: bool = True,
    ) -> ToolExecutionResult:
        t0 = time.monotonic()

        if tool_name not in TOOL_ALLOWLIST:
            return ToolExecutionResult(
                ok=False,
                tool_name=tool_name,
                error=f"工具不在允许白名单中：{tool_name}（允许：{list(TOOL_ALLOWLIST)}）",
                retryable=False,
                latency_ms=(time.monotonic() - t0) * 1000.0,
            )

        if not isinstance(arguments, dict):
            return ToolExecutionResult(
                ok=False,
                tool_name=tool_name,
                error="工具参数必须为 JSON 对象（dict）",
                retryable=False,
                latency_ms=(time.monotonic() - t0) * 1000.0,
            )

        # 1. Validate arguments before executing or injecting runtime faults
        try:
            if tool_name == "search_documents":
                parsed_args: BaseModel = SearchDocumentsArgs.model_validate(arguments)
            elif tool_name == "read_chunks":
                parsed_args = ReadChunksArgs.model_validate(arguments)
            elif tool_name == "validate_result":
                parsed_args = ValidateResultArgs.model_validate(arguments)
            elif tool_name == "check_support":
                parsed_args = CheckSupportArgs.model_validate(arguments)
                parsed_args.resolved_specs()
            elif tool_name == "export_markdown":
                parsed_args = ExportMarkdownArgs.model_validate(arguments)
            else:
                return ToolExecutionResult(
                    ok=False,
                    tool_name=tool_name,
                    error=f"未实现工具：{tool_name}",
                    retryable=False,
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                )
        except ValidationError as exc:
            first_err = exc.errors()[0].get("msg", str(exc)) if exc.errors() else str(exc)
            return ToolExecutionResult(
                ok=False,
                tool_name=tool_name,
                error=f"工具参数校验失败（{tool_name}）：{first_err}",
                retryable=False,
                latency_ms=(time.monotonic() - t0) * 1000.0,
            )
        except ValueError as exc:
            return ToolExecutionResult(
                ok=False,
                tool_name=tool_name,
                error=f"工具参数校验失败（{tool_name}）：{exc}",
                retryable=False,
                latency_ms=(time.monotonic() - t0) * 1000.0,
            )

        # 2. Check deterministic fault injection
        should_fail, retryable, fault_msg = self.fault_injector.check_and_consume(tool_name)
        if should_fail:
            return ToolExecutionResult(
                ok=False,
                tool_name=tool_name,
                error=fault_msg,
                retryable=retryable,
                latency_ms=(time.monotonic() - t0) * 1000.0,
            )

        # 3. Execute tool
        try:
            if isinstance(parsed_args, SearchDocumentsArgs):
                return self._run_search(parsed_args, task_id=task_id, log_event=log_retrieval_event, t0=t0)
            if isinstance(parsed_args, ReadChunksArgs):
                return self._run_read_chunks(parsed_args, t0=t0)
            if isinstance(parsed_args, ValidateResultArgs):
                return self._run_validate_result(parsed_args, t0=t0)
            if isinstance(parsed_args, CheckSupportArgs):
                return self._run_check_support(parsed_args, task_id=task_id, t0=t0)
            if isinstance(parsed_args, ExportMarkdownArgs):
                return self._run_export_markdown(parsed_args, t0=t0)
        except (PathTraversalError, ValueError) as exc:
            return ToolExecutionResult(
                ok=False,
                tool_name=tool_name,
                error=str(exc),
                retryable=False,
                latency_ms=(time.monotonic() - t0) * 1000.0,
            )
        except Exception as exc:
            return ToolExecutionResult(
                ok=False,
                tool_name=tool_name,
                error=f"工具执行异常（{tool_name}）：{exc}",
                retryable=True,
                latency_ms=(time.monotonic() - t0) * 1000.0,
            )

        return ToolExecutionResult(
            ok=False,
            tool_name=tool_name,
            error=f"未知工具调用路径：{tool_name}",
            latency_ms=(time.monotonic() - t0) * 1000.0,
        )

    def _run_search(
        self,
        args: SearchDocumentsArgs,
        *,
        task_id: str,
        log_event: bool,
        t0: float,
    ) -> ToolExecutionResult:
        hits = self.retriever.search(
            args.query,
            doc_ids=args.doc_ids,
            top_k=args.top_k,
            task_id=task_id,
            log_event=log_event,
        )
        items = [
            {
                "chunk_id": rc.chunk.chunk_id,
                "doc_id": rc.chunk.doc_id,
                "doc_title": rc.chunk.doc_title,
                "location": rc.chunk.location,
                "score": round(float(rc.score), 4),
                "preview": rc.chunk.text[:220],
            }
            for rc in hits
        ]
        top_score = items[0]["score"] if items else 0.0
        unique_docs = sorted({rc.chunk.doc_id for rc in hits})
        summary = (
            f"检索“{args.query[:36]}”命中 {len(hits)} 条分块（覆盖 {len(unique_docs)} 份文档，最高相似度 {top_score:.3f}）"
        )
        return ToolExecutionResult(
            ok=True,
            tool_name="search_documents",
            data={
                "query": args.query,
                "hits": items,
                "retrieved_chunks": hits,
                "top_score": top_score,
                "doc_ids": unique_docs,
            },
            summary=summary,
            latency_ms=(time.monotonic() - t0) * 1000.0,
        )

    def _run_read_chunks(self, args: ReadChunksArgs, *, t0: float) -> ToolExecutionResult:
        chunks = self.retriever.read_chunks(args.chunk_ids)
        found_ids = {c.chunk_id for c in chunks}
        missing_ids = [cid for cid in args.chunk_ids if cid not in found_ids]
        if not chunks:
            return ToolExecutionResult(
                ok=False,
                tool_name="read_chunks",
                data={"chunks": [], "missing_chunk_ids": missing_ids},
                error=f"未找到任何指定的 chunk_id：{missing_ids}",
                retryable=False,
                latency_ms=(time.monotonic() - t0) * 1000.0,
            )
        summary = f"读取 {len(chunks)}/{len(args.chunk_ids)} 个完整分块"
        if missing_ids:
            summary += f"（缺失 {len(missing_ids)} 个：{missing_ids[:3]}）"
        return ToolExecutionResult(
            ok=True,
            tool_name="read_chunks",
            data={
                "chunks": chunks,
                "found_chunk_ids": [c.chunk_id for c in chunks],
                "missing_chunk_ids": missing_ids,
            },
            summary=summary,
            latency_ms=(time.monotonic() - t0) * 1000.0,
        )

    def _run_validate_result(self, args: ValidateResultArgs, *, t0: float) -> ToolExecutionResult:
        report = validate_agent_output(args)
        if report.passed:
            summary = (
                f"校验通过：有效引用 {len(report.valid_citations)} 条"
                f"（覆盖 {len(report.cited_doc_ids)} 份文档），无效引用 0 条"
            )
        else:
            summary = f"校验未通过（{len(report.issues)} 项问题）：{'; '.join(report.issues[:2])}"
        return ToolExecutionResult(
            ok=True,
            tool_name="validate_result",
            data={"report": report},
            summary=summary,
            latency_ms=(time.monotonic() - t0) * 1000.0,
        )

    def _run_check_support(
        self,
        args: CheckSupportArgs,
        *,
        task_id: str,
        t0: float,
    ) -> ToolExecutionResult:
        if self.support_evaluator is None:
            return ToolExecutionResult(
                ok=False,
                tool_name="check_support",
                error="未配置引用支持性校验器（support_evaluator is None）",
                retryable=False,
                latency_ms=(time.monotonic() - t0) * 1000.0,
            )
        specs = args.resolved_specs()
        all_cids: list[str] = []
        seen: set[str] = set()
        for sp in specs:
            for cid in sp.chunk_ids:
                if cid not in seen:
                    seen.add(cid)
                    all_cids.append(cid)
        chunks_by_id = {c.chunk_id: c for c in self.retriever.read_chunks(all_cids)}
        resolved: list[tuple[str, list[str], list[Chunk]]] = []
        for sp in specs:
            found_chunks = [chunks_by_id[cid] for cid in sp.chunk_ids if cid in chunks_by_id]
            resolved.append((sp.claim, list(sp.chunk_ids), found_chunks))

        report, events = self.support_evaluator(resolved, task_id)
        if report.passed:
            summary = (
                f"支持性校验通过：检查 {report.checked_claims} 条断言"
                f"（支持 {report.supported_count} / 不确定 {report.uncertain_count} / 不支持 0）"
            )
        else:
            summary = (
                f"支持性校验检出 {report.unsupported_count} 条不支持断言"
                f"（共检查 {report.checked_claims} 条，支持 {report.supported_count} / 不确定 {report.uncertain_count}）"
            )
        return ToolExecutionResult(
            ok=True,
            tool_name="check_support",
            data={"report": report, "events": events},
            summary=summary,
            latency_ms=(time.monotonic() - t0) * 1000.0,
        )

    def _run_export_markdown(self, args: ExportMarkdownArgs, *, t0: float) -> ToolExecutionResult:
        target = resolve_safe_export_path(
            self.export_dir,
            task_id=args.task_id,
            filename=args.filename,
        )
        self.export_dir.mkdir(parents=True, exist_ok=True)
        content_bytes = args.content.encode("utf-8")
        target.write_bytes(content_bytes)
        artifact = ExportArtifact(
            path=str(target),
            filename=target.name,
            size_bytes=len(content_bytes),
        )
        return ToolExecutionResult(
            ok=True,
            tool_name="export_markdown",
            data={"artifact": artifact},
            summary=f"已导出 Markdown 至 {artifact.filename}（{artifact.size_bytes} 字节）",
            latency_ms=(time.monotonic() - t0) * 1000.0,
        )

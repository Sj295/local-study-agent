"""Local Ollama model adapter with schema validation, digest verification, and truncation detection."""

from __future__ import annotations

import json
import re
import time
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel

from local_study_agent.config import LocalModelConfig
from local_study_agent.models.base import ModelAdapter
from local_study_agent.schemas import RunEvent, StructuredPlan, ToolSelection

TModel = TypeVar("TModel", bound=BaseModel)

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL)


class ModelOutputValidationError(ValueError):
    """Structured output parse/validation failure carrying the recorded RunEvent."""

    def __init__(self, message: str, event: RunEvent | None = None) -> None:
        super().__init__(message)
        self.event = event


def _extract_json_text(raw: str) -> str:
    text = raw.strip()
    if text.startswith("{") and text.endswith("}"):
        return text
    match = _JSON_BLOCK_RE.search(text)
    if match:
        return match.group(1).strip()
    first = text.find("{")
    last = text.rfind("}")
    if first != -1 and last != -1 and last > first:
        return text[first : last + 1]
    return text


class OllamaAdapter(ModelAdapter):
    """Adapter for local Ollama HTTP API (/api/chat, /api/tags, /api/ps, /api/show)."""

    def __init__(self, config: LocalModelConfig, *, model_name_override: str | None = None) -> None:
        self.config = config
        self.base_url = config.base_url.rstrip("/")
        self.model_id = model_name_override or config.model_name
        self._timeout = httpx.Timeout(config.timeout_seconds, connect=10.0)

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        is_local = any(h in self.base_url for h in ("127.0.0.1", "localhost", "::1"))
        with httpx.Client(timeout=self._timeout, trust_env=not is_local) as client:
            resp = client.request(method, url, json=payload)
            resp.raise_for_status()
            return resp.json()

    def list_models(self) -> list[dict[str, Any]]:
        return self._request("GET", "/api/tags").get("models", [])

    def list_running(self) -> list[dict[str, Any]]:
        return self._request("GET", "/api/ps").get("models", [])

    def show_model(self, model_name: str | None = None) -> dict[str, Any]:
        return self._request("POST", "/api/show", {"model": model_name or self.model_id})

    def get_model_digest(self, model_name: str | None = None) -> str | None:
        target = model_name or self.model_id
        for m in self.list_models():
            if m.get("name") == target or m.get("model") == target:
                return m.get("digest")
        return None

    def health_check(self) -> dict[str, Any]:
        models = self.list_models()
        installed = {m.get("name"): m.get("digest", "") for m in models}
        digest = installed.get(self.model_id)
        return {
            "reachable": True,
            "base_url": self.base_url,
            "model_name": self.model_id,
            "model_installed": digest is not None,
            "actual_digest": digest,
            "expected_digest": self.config.expected_digest
            if self.model_id == self.config.model_name
            else self.config.fallback_expected_digest,
            "digest_matches": (
                digest == self.config.expected_digest
                if self.model_id == self.config.model_name
                else digest == self.config.fallback_expected_digest
            ),
            "installed_models": installed,
        }

    def chat_raw(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        response_schema: dict[str, Any] | None = None,
        num_predict: int | None = None,
    ) -> tuple[dict[str, Any], float]:
        body: dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "think": self.config.think,
            "stream": False,
            "keep_alive": self.config.keep_alive,
            "options": {
                "num_ctx": self.config.num_ctx,
                "num_predict": num_predict or self.config.num_predict,
                "temperature": self.config.temperature,
                "seed": self.config.seed,
            },
        }
        if tools is not None:
            body["tools"] = tools
        if response_schema is not None:
            body["format"] = response_schema

        t0 = time.monotonic()
        raw = self._request("POST", "/api/chat", body)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        return raw, elapsed_ms

    def _build_event(
        self,
        *,
        raw: dict[str, Any],
        latency_ms: float,
        stage: str,
        task_id: str = "",
        tool_name: str = "",
        error: str | None = None,
    ) -> RunEvent:
        eval_count = raw.get("eval_count")
        eval_duration = raw.get("eval_duration") or 0
        load_duration = raw.get("load_duration") or 0
        tps = (eval_count / (eval_duration / 1e9)) if (eval_count and eval_duration > 0) else None
        return RunEvent(
            task_id=task_id,
            stage=stage,
            model_id=self.model_id,
            tool_name=tool_name,
            latency_ms=latency_ms,
            prompt_tokens=raw.get("prompt_eval_count"),
            completion_tokens=eval_count,
            cost_cny=0.0,
            done_reason=raw.get("done_reason"),
            error=error,
            metadata={
                "load_seconds": round(load_duration / 1e9, 4) if load_duration else 0.0,
                "tokens_per_second": round(tps, 2) if tps is not None else None,
            },
        )

    def generate_plan(
        self,
        goal: str,
        *,
        available_tools: list[str],
        context_hint: str = "",
        task_id: str = "",
    ) -> tuple[StructuredPlan, RunEvent]:
        sys_prompt = (
            "你是课程资料学习助手的任务规划器。请严格输出符合 JSON Schema 的中文执行计划，"
            "每一步必须从可用工具列表中选择 tool_name，步骤数不超过 6 步，不要输出额外解释。"
        )
        user_prompt = (
            f"用户目标：{goal}\n"
            f"可用工具：{', '.join(available_tools)}\n"
            + (f"资料说明：{context_hint}\n" if context_hint else "")
            + "请给出清晰、可执行的分步计划 JSON。"
        )
        return self.generate_result(
            user_prompt,
            schema_model=StructuredPlan,
            system_prompt=sys_prompt,
            task_id=task_id,
            stage="generate_plan",
        )

    def select_tool(
        self,
        instruction: str,
        *,
        tools: list[dict[str, Any]],
        system_prompt: str | None = None,
        task_id: str = "",
    ) -> tuple[ToolSelection, RunEvent]:
        sys_msg = system_prompt or (
            "你是课程资料助手。需要查询、读取或校验资料时，请直接调用提供的工具，"
            "严格遵守参数类型与范围要求，不要编造未检索到的内容。"
        )
        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": instruction},
        ]
        raw, elapsed_ms = self.chat_raw(messages, tools=tools)
        msg = raw.get("message", {})
        tool_calls = msg.get("tool_calls") or []
        if tool_calls:
            fn = tool_calls[0].get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"_raw": args}
            sel = ToolSelection(
                tool_name=str(fn.get("name", "")),
                arguments=args if isinstance(args, dict) else {},
                raw_content=str(msg.get("content", "")),
                done_reason=raw.get("done_reason"),
            )
            ev = self._build_event(
                raw=raw,
                latency_ms=elapsed_ms,
                stage="select_tool",
                task_id=task_id,
                tool_name=sel.tool_name,
            )
            return sel, ev

        sel = ToolSelection(
            tool_name="",
            arguments={},
            raw_content=str(msg.get("content", "")),
            done_reason=raw.get("done_reason"),
        )
        ev = self._build_event(
            raw=raw,
            latency_ms=elapsed_ms,
            stage="select_tool",
            task_id=task_id,
            error="模型未返回工具调用",
        )
        return sel, ev

    def generate_result(
        self,
        prompt: str,
        *,
        schema_model: type[TModel],
        system_prompt: str | None = None,
        task_id: str = "",
        stage: str = "generate_result",
        num_predict: int | None = None,
    ) -> tuple[TModel, RunEvent]:
        sys_msg = system_prompt or (
            "你是严谨的中文课程资料学习助手。仅依据提供的证据回答，严格按给定 JSON Schema 输出，"
            "不要输出思考过程或额外说明，不得编造资料中不存在的来源或数值。"
        )
        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": prompt},
        ]
        schema = schema_model.model_json_schema()
        raw, elapsed_ms = self.chat_raw(
            messages,
            response_schema=schema,
            num_predict=num_predict,
        )
        content = str(raw.get("message", {}).get("content", ""))
        done_reason = raw.get("done_reason")
        try:
            parsed = schema_model.model_validate_json(_extract_json_text(content))
        except Exception as exc:
            ev = self._build_event(
                raw=raw,
                latency_ms=elapsed_ms,
                stage=stage,
                task_id=task_id,
                error=f"结构化解析失败（done_reason={done_reason}）：{exc}",
            )
            raise ModelOutputValidationError(ev.error or "结构化解析失败", event=ev) from exc

        err = "输出达到长度上限（truncated）" if done_reason == "length" else None
        ev = self._build_event(
            raw=raw,
            latency_ms=elapsed_ms,
            stage=stage,
            task_id=task_id,
            error=err,
        )
        return parsed, ev

    def unload(self) -> None:
        try:
            self._request("POST", "/api/generate", {"model": self.model_id, "keep_alive": 0})
        except Exception:
            pass

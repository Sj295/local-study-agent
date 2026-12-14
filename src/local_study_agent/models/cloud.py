"""Single OpenAI-compatible cloud model adapter (DashScope deepseek-v4.1-flash-1017) with unbypassable budget guard."""

from __future__ import annotations

import json
import time
from typing import Any, Literal, TypeVar

import httpx
from pydantic import BaseModel

from local_study_agent.budget import (
    BudgetDenialError,
    BudgetLedger,
    BudgetReservation,
    estimate_messages_tokens,
)
from local_study_agent.config import CloudModelConfig, resolve_cloud_api_key
from local_study_agent.models.base import ModelAdapter
from local_study_agent.models.ollama import ModelOutputValidationError, _extract_json_text
from local_study_agent.schemas import RunEvent, StructuredPlan, ToolSelection

TModel = TypeVar("TModel", bound=BaseModel)

CloudErrorCode = Literal["timeout", "api_error", "auth_error", "config_error", "budget_denied"]


class CloudModelError(RuntimeError):
    """Structured cloud invocation error carrying sanitized RunEvent and conservative settled cost."""

    def __init__(
        self,
        error_code: CloudErrorCode,
        message: str,
        *,
        retryable: bool = False,
        event: RunEvent | None = None,
        cost_cny: float = 0.0,
        cost_unknown: bool = False,
    ) -> None:
        super().__init__(message)
        self.error_code: CloudErrorCode = error_code
        self.retryable = retryable
        self.event = event
        self.cost_cny = cost_cny
        self.cost_unknown = cost_unknown


def _sanitize_secret(text: str, secret: str) -> str:
    if not secret:
        return text
    return text.replace(secret, "<REDACTED_API_KEY>")


def _compact_schema_guide(schema_model: type[BaseModel]) -> str:
    """Serialize compact Pydantic JSON schema instructions for json_object-mode cloud models."""
    schema = schema_model.model_json_schema()
    return json.dumps(schema, ensure_ascii=False, separators=(",", ":"))


class CloudOpenAIAdapter(ModelAdapter):
    """OpenAI-compatible cloud adapter (DashScope /chat/completions) guarded by BudgetLedger."""

    def __init__(
        self,
        config: CloudModelConfig,
        *,
        api_key: str | None = None,
        model_id_override: str | None = None,
        ledger: BudgetLedger | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.config = config
        self.base_url = config.base_url.rstrip("/")
        self.model_id = model_id_override or config.model_id
        self._explicit_api_key = api_key
        self._default_ledger = ledger
        self._transport = transport
        self._timeout = httpx.Timeout(config.timeout_seconds, connect=15.0)

    def _get_api_key(self) -> str:
        if self._explicit_api_key is not None:
            return self._explicit_api_key.strip()
        return resolve_cloud_api_key()

    def _effective_ledger(self, ledger_override: BudgetLedger | None = None) -> BudgetLedger:
        if ledger_override is not None:
            return ledger_override
        if self._default_ledger is not None:
            return self._default_ledger
        return BudgetLedger.from_cloud_config(self.config)

    def health_check(self, *, probe: bool = False) -> dict[str, Any]:
        """Inspect cloud configuration safely (no network call unless probe=True)."""
        key = self._get_api_key()
        info: dict[str, Any] = {
            "enabled": self.config.enabled,
            "provider": self.config.provider,
            "base_url": self.base_url,
            "model_id": self.model_id,
            "api_version": self.config.api_version,
            "enable_thinking": self.config.enable_thinking,
            "api_key_configured": bool(key),
            "price_date": self.config.pricing.price_date,
            "pricing_known": self.config.pricing.is_known,
            "input_per_1m_cny": self.config.pricing.input_per_1m_cny,
            "output_per_1m_cny": self.config.pricing.output_per_1m_cny,
            "max_requests_per_task": self.config.max_requests_per_task,
            "max_budget_cny": self.config.max_budget_cny,
            "max_experiment_budget_cny": self.config.max_experiment_budget_cny,
            "router_version": self.config.router_version,
            "probed": False,
        }
        if not probe:
            return info

        if not self.config.enabled:
            info["probe_ok"] = False
            info["probe_error"] = "cloud_model.enabled=false（离线默认关闭）"
            return info
        if not key or not self.base_url or not self.model_id:
            info["probe_ok"] = False
            info["probe_error"] = "缺少 CLOUD_API_KEY / base_url / model_id"
            return info

        probe_ledger = BudgetLedger(
            cloud_enabled=True,
            max_cloud_calls=1,
            max_cost_cny=min(0.05, max(0.01, self.config.max_budget_cny or 0.05)),
            max_input_tokens_per_call=512,
            pricing=self.config.pricing,
            task_id="doctor_probe",
        )
        try:
            raw, elapsed_ms, cost_cny, cost_unknown, _res = self._post_chat(
                messages=[
                    {"role": "system", "content": "Return compact JSON only."},
                    {"role": "user", "content": 'Return JSON: {"ok": true}'},
                ],
                stage="cloud_health_probe",
                task_id="doctor_probe",
                max_tokens=32,
                response_format={"type": "json_object"},
                ledger=probe_ledger,
            )
            info["probed"] = True
            info["probe_ok"] = True
            info["probe_latency_ms"] = round(elapsed_ms, 1)
            info["probe_cost_cny"] = cost_cny
            info["probe_cost_unknown"] = cost_unknown
            info["probe_model_returned"] = raw.get("model", self.model_id)
        except Exception as exc:
            info["probed"] = True
            info["probe_ok"] = False
            info["probe_error"] = _sanitize_secret(str(exc), key)
        return info

    def _build_event(
        self,
        *,
        stage: str,
        task_id: str,
        latency_ms: float,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        cost_cny: float = 0.0,
        cost_unknown: bool = False,
        done_reason: str | None = None,
        tool_name: str = "",
        error: str | None = None,
        escalation_reason: str | None = None,
        reservation: BudgetReservation | None = None,
        upload_meta: dict[str, Any] | None = None,
        extra_meta: dict[str, Any] | None = None,
    ) -> RunEvent:
        meta: dict[str, Any] = {
            "is_cloud": True,
            "provider": self.config.provider,
            "api_version": self.config.api_version,
            "price_date": self.config.pricing.price_date,
            "cost_unknown": cost_unknown,
        }
        if reservation is not None:
            meta["reservation_id"] = reservation.reservation_id
            meta["reserved_cost_cny"] = reservation.reserved_cost_cny
        if upload_meta:
            meta.update(upload_meta)
        if extra_meta:
            meta.update(extra_meta)
        return RunEvent(
            task_id=task_id,
            stage=stage,
            model_id=self.model_id,
            tool_name=tool_name,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_cny=cost_cny,
            done_reason=done_reason,
            error=error,
            escalation_reason=escalation_reason,
            metadata=meta,
        )

    def _post_chat(
        self,
        *,
        messages: list[dict[str, Any]],
        stage: str,
        task_id: str = "",
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        ledger: BudgetLedger | None = None,
        escalation_reason: str | None = None,
        upload_meta: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], float, float, bool, BudgetReservation]:
        """Execute one OpenAI-compatible /chat/completions request strictly behind BudgetLedger."""
        active_ledger = self._effective_ledger(ledger)
        eff_max_tokens = int(max_tokens or self.config.max_tokens)
        est_input_tokens = estimate_messages_tokens(messages, tools=tools)

        # 1. UNBYPASSABLE PRE-CALL RESERVATION (executes BEFORE any network or key check)
        try:
            reservation = active_ledger.reserve(
                stage=stage,
                estimated_input_tokens=est_input_tokens,
                max_output_tokens=eff_max_tokens,
                task_id=task_id,
            )
        except BudgetDenialError as exc:
            ev = self._build_event(
                stage=f"{stage}_budget_denied",
                task_id=task_id,
                latency_ms=0.0,
                cost_cny=0.0,
                cost_unknown=active_ledger.cost_unknown,
                error=str(exc),
                escalation_reason=escalation_reason,
                upload_meta=upload_meta,
                extra_meta={"denial_code": exc.reason_code},
            )
            raise CloudModelError(
                "budget_denied",
                str(exc),
                retryable=False,
                event=ev,
                cost_cny=0.0,
                cost_unknown=active_ledger.cost_unknown,
            ) from exc

        # 2. Validate endpoint & API key (never leaks key)
        api_key = self._get_api_key()
        if not self.base_url or not self.model_id or not api_key:
            missing = [
                name
                for name, val in (
                    ("CLOUD_API_BASE_URL", self.base_url),
                    ("CLOUD_MODEL_ID", self.model_id),
                    ("CLOUD_API_KEY", api_key),
                )
                if not val
            ]
            msg = f"云端配置不完整，缺少：{', '.join(missing)}"
            settled_cost, unknown = active_ledger.settle_error(
                reservation, conservative_charge=False, error=msg
            )
            ev = self._build_event(
                stage=f"{stage}_config_error",
                task_id=task_id,
                latency_ms=0.0,
                cost_cny=settled_cost,
                cost_unknown=unknown,
                error=msg,
                escalation_reason=escalation_reason,
                reservation=reservation,
                upload_meta=upload_meta,
            )
            raise CloudModelError(
                "config_error",
                msg,
                retryable=False,
                event=ev,
                cost_cny=settled_cost,
                cost_unknown=unknown,
            )

        body: dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "temperature": self.config.temperature,
            "seed": self.config.seed,
            "max_tokens": eff_max_tokens,
            "stream": False,
            "enable_thinking": self.config.enable_thinking,
        }
        if response_format is not None:
            body["response_format"] = response_format
        if tools is not None:
            body["tools"] = tools

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        t0 = time.monotonic()
        try:
            with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
                resp = client.post(url, headers=headers, json=body)
                resp.raise_for_status()
                raw = resp.json()
        except httpx.TimeoutException as exc:
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            msg = f"云端 API 请求超时（>{self.config.timeout_seconds}s，按保守预留费用入账）：{_sanitize_secret(str(exc), api_key)}"
            settled_cost, unknown = active_ledger.settle_timeout(reservation, error=msg)
            ev = self._build_event(
                stage=f"{stage}_timeout",
                task_id=task_id,
                latency_ms=elapsed_ms,
                cost_cny=settled_cost,
                cost_unknown=unknown,
                done_reason="timeout",
                error=msg,
                escalation_reason=escalation_reason,
                reservation=reservation,
                upload_meta=upload_meta,
            )
            raise CloudModelError(
                "timeout",
                msg,
                retryable=True,
                event=ev,
                cost_cny=settled_cost,
                cost_unknown=unknown,
            ) from exc
        except httpx.HTTPStatusError as exc:
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            status_code = exc.response.status_code
            snippet = _sanitize_secret(exc.response.text[:240], api_key)
            err_code: CloudErrorCode = "auth_error" if status_code in {401, 403} else "api_error"
            retryable = status_code in {429, 500, 502, 503, 504}
            msg = f"云端 API 返回 HTTP {status_code}：{snippet}"
            settled_cost, unknown = active_ledger.settle_error(
                reservation, conservative_charge=False, error=msg
            )
            ev = self._build_event(
                stage=f"{stage}_http_error",
                task_id=task_id,
                latency_ms=elapsed_ms,
                cost_cny=settled_cost,
                cost_unknown=unknown,
                done_reason=f"http_{status_code}",
                error=msg,
                escalation_reason=escalation_reason,
                reservation=reservation,
                upload_meta=upload_meta,
                extra_meta={"http_status": status_code},
            )
            raise CloudModelError(
                err_code,
                msg,
                retryable=retryable,
                event=ev,
                cost_cny=settled_cost,
                cost_unknown=unknown,
            ) from exc
        except (httpx.RequestError, ValueError) as exc:
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            msg = f"云端 API 网络或响应异常（按保守预留费用入账）：{_sanitize_secret(str(exc), api_key)}"
            settled_cost, unknown = active_ledger.settle_error(
                reservation, conservative_charge=True, error=msg
            )
            ev = self._build_event(
                stage=f"{stage}_network_error",
                task_id=task_id,
                latency_ms=elapsed_ms,
                cost_cny=settled_cost,
                cost_unknown=unknown,
                done_reason="network_error",
                error=msg,
                escalation_reason=escalation_reason,
                reservation=reservation,
                upload_meta=upload_meta,
            )
            raise CloudModelError(
                "api_error",
                msg,
                retryable=True,
                event=ev,
                cost_cny=settled_cost,
                cost_unknown=unknown,
            ) from exc

        elapsed_ms = (time.monotonic() - t0) * 1000.0
        usage = raw.get("usage") or {}
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        if prompt_tokens is not None:
            prompt_tokens = int(prompt_tokens)
        if completion_tokens is not None:
            completion_tokens = int(completion_tokens)

        settled_cost, unknown = active_ledger.settle(
            reservation,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
        return raw, elapsed_ms, settled_cost, unknown, reservation

    def generate_plan(
        self,
        goal: str,
        *,
        available_tools: list[str],
        context_hint: str = "",
        task_id: str = "",
        ledger: BudgetLedger | None = None,
        escalation_reason: str | None = None,
    ) -> tuple[StructuredPlan, RunEvent]:
        sys_prompt = (
            "你是课程资料学习助手的任务规划器。请严格输出符合 JSON Schema 的中文执行计划 JSON，"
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
            stage="cloud_generate_plan",
            ledger=ledger,
            escalation_reason=escalation_reason,
        )

    def select_tool(
        self,
        instruction: str,
        *,
        tools: list[dict[str, Any]],
        system_prompt: str | None = None,
        task_id: str = "",
        ledger: BudgetLedger | None = None,
        escalation_reason: str | None = None,
    ) -> tuple[ToolSelection, RunEvent]:
        sys_msg = system_prompt or (
            "你是课程资料助手。需要查询、读取或校验资料时，请直接调用提供的工具，"
            "严格遵守参数类型与范围要求，不要编造未检索到的内容。"
        )
        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": instruction},
        ]
        raw, elapsed_ms, cost_cny, cost_unknown, res = self._post_chat(
            messages=messages,
            stage="cloud_select_tool",
            task_id=task_id,
            tools=tools,
            ledger=ledger,
            escalation_reason=escalation_reason,
        )
        choices = raw.get("choices") or []
        choice = choices[0] if choices else {}
        msg = choice.get("message") or {}
        finish_reason = choice.get("finish_reason")
        usage = raw.get("usage") or {}

        tool_calls = msg.get("tool_calls") or []
        if tool_calls:
            fn = tool_calls[0].get("function") or {}
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"_raw": args}
            sel = ToolSelection(
                tool_name=str(fn.get("name", "")),
                arguments=args if isinstance(args, dict) else {},
                raw_content=str(msg.get("content") or ""),
                done_reason=finish_reason,
            )
            ev = self._build_event(
                stage="cloud_select_tool",
                task_id=task_id,
                latency_ms=elapsed_ms,
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                cost_cny=cost_cny,
                cost_unknown=cost_unknown,
                done_reason=finish_reason,
                tool_name=sel.tool_name,
                escalation_reason=escalation_reason,
                reservation=res,
            )
            return sel, ev

        sel = ToolSelection(
            tool_name="",
            arguments={},
            raw_content=str(msg.get("content") or ""),
            done_reason=finish_reason,
        )
        ev = self._build_event(
            stage="cloud_select_tool",
            task_id=task_id,
            latency_ms=elapsed_ms,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            cost_cny=cost_cny,
            cost_unknown=cost_unknown,
            done_reason=finish_reason,
            error="云端模型未返回工具调用",
            escalation_reason=escalation_reason,
            reservation=res,
        )
        return sel, ev

    def generate_result(
        self,
        prompt: str,
        *,
        schema_model: type[TModel],
        system_prompt: str | None = None,
        task_id: str = "",
        stage: str = "cloud_generate_result",
        num_predict: int | None = None,
        ledger: BudgetLedger | None = None,
        escalation_reason: str | None = None,
        upload_meta: dict[str, Any] | None = None,
    ) -> tuple[TModel, RunEvent]:
        schema_guide = _compact_schema_guide(schema_model)
        base_sys = system_prompt or (
            "你是严谨的中文课程资料学习助手。仅依据提供的证据回答，严格输出单个合法 JSON 对象，"
            "不要输出思考过程、Markdown 代码块围栏或额外说明，不得编造资料中不存在的来源或数值。"
        )
        full_sys = (
            f"{base_sys}\n\n"
            "【严格 JSON Schema 要求】你必须只返回一个严格符合以下 JSON Schema 的 JSON 对象（不要输出额外文字）：\n"
            f"{schema_guide}"
        )
        user_prompt = prompt if "json" in prompt.lower() else f"{prompt}\n\n请仅输出严格合法的 JSON 对象。"
        messages = [
            {"role": "system", "content": full_sys},
            {"role": "user", "content": user_prompt},
        ]

        raw, elapsed_ms, cost_cny, cost_unknown, res = self._post_chat(
            messages=messages,
            stage=stage,
            task_id=task_id,
            max_tokens=num_predict or self.config.max_tokens,
            response_format={"type": "json_object"},
            ledger=ledger,
            escalation_reason=escalation_reason,
            upload_meta=upload_meta,
        )

        choices = raw.get("choices") or []
        choice = choices[0] if choices else {}
        msg = choice.get("message") or {}
        content = str(msg.get("content") or "")
        finish_reason = choice.get("finish_reason")
        done_reason = "length" if finish_reason == "length" else finish_reason
        usage = raw.get("usage") or {}

        try:
            parsed = schema_model.model_validate_json(_extract_json_text(content))
        except Exception as exc:
            ev = self._build_event(
                stage=stage,
                task_id=task_id,
                latency_ms=elapsed_ms,
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                cost_cny=cost_cny,
                cost_unknown=cost_unknown,
                done_reason=done_reason,
                error=f"云端结构化解析失败（done_reason={done_reason}）：{exc}",
                escalation_reason=escalation_reason,
                reservation=res,
                upload_meta=upload_meta,
            )
            raise ModelOutputValidationError(ev.error or "云端结构化解析失败", event=ev) from exc

        err = "云端输出达到长度上限（truncated）" if done_reason == "length" else None
        ev = self._build_event(
            stage=stage,
            task_id=task_id,
            latency_ms=elapsed_ms,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            cost_cny=cost_cny,
            cost_unknown=cost_unknown,
            done_reason=done_reason,
            error=err,
            escalation_reason=escalation_reason,
            reservation=res,
            upload_meta=upload_meta,
            extra_meta={"returned_model": raw.get("model", self.model_id)},
        )
        return parsed, ev

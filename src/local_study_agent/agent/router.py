"""Router v1: observable-event escalation policy with strict budget and scope gates."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from local_study_agent.budget import BudgetLedger
from local_study_agent.schemas import AgentExecutionMode

# Observable Router v1 triggers (PR3)
TRIGGER_V1_STRUCTURED_INVALID = "v1_T1_structured_output_invalid"
TRIGGER_V1_TOOL_FAILED = "v1_T2_tool_call_or_arg_failed"
TRIGGER_V1_VALIDATION_FAILED = "v1_T3_validation_failed"

V1_TRIGGER_DESCRIPTIONS: dict[str, str] = {
    TRIGGER_V1_STRUCTURED_INVALID: "触发器 1（结构化输出不合法，本地修复后仍失败）",
    TRIGGER_V1_TOOL_FAILED: "触发器 2（工具参数或计划调用非法，本地修复后仍失败）",
    TRIGGER_V1_VALIDATION_FAILED: "触发器 3（输出未满足可检验约束，如题量/天数/引用 ID 校验修复后仍失败）",
}

V1TriggerCode = Literal[
    "v1_T1_structured_output_invalid",
    "v1_T2_tool_call_or_arg_failed",
    "v1_T3_validation_failed",
]


class RoutingDecision(BaseModel):
    should_escalate: bool
    router_version: str = "v1"
    trigger_code: str
    stage: str
    reason: str
    denied_reason: str | None = None


class RouterV1:
    """Deterministic observable-event escalation router (PR3 v1)."""

    version: str = "v1"

    def decide_escalation(
        self,
        *,
        mode: AgentExecutionMode,
        trigger_code: str,
        stage: str,
        detail: str,
        cloud_adapter_available: bool,
        ledger: BudgetLedger | None,
        estimated_input_tokens: int,
        max_output_tokens: int,
    ) -> RoutingDecision:
        if mode == "local":
            return RoutingDecision(
                should_escalate=False,
                router_version=self.version,
                trigger_code=trigger_code,
                stage=stage,
                reason=detail,
                denied_reason="mode_local",
            )
        if mode == "cloud":
            return RoutingDecision(
                should_escalate=False,
                router_version=self.version,
                trigger_code=trigger_code,
                stage=stage,
                reason=detail,
                denied_reason="already_cloud_mode",
            )
        if trigger_code not in V1_TRIGGER_DESCRIPTIONS:
            return RoutingDecision(
                should_escalate=False,
                router_version=self.version,
                trigger_code=trigger_code,
                stage=stage,
                reason=detail,
                denied_reason="unsupported_trigger_for_v1",
            )
        if not cloud_adapter_available:
            return RoutingDecision(
                should_escalate=False,
                router_version=self.version,
                trigger_code=trigger_code,
                stage=stage,
                reason=detail,
                denied_reason="cloud_adapter_unavailable",
            )
        if ledger is None:
            return RoutingDecision(
                should_escalate=False,
                router_version=self.version,
                trigger_code=trigger_code,
                stage=stage,
                reason=detail,
                denied_reason="missing_budget_ledger",
            )

        ok, denial_code, denial_msg = ledger.can_afford(estimated_input_tokens, max_output_tokens)
        if not ok:
            return RoutingDecision(
                should_escalate=False,
                router_version=self.version,
                trigger_code=trigger_code,
                stage=stage,
                reason=f"{detail}（未升级：{denial_msg}）",
                denied_reason=denial_code,
            )

        return RoutingDecision(
            should_escalate=True,
            router_version=self.version,
            trigger_code=trigger_code,
            stage=stage,
            reason=f"{V1_TRIGGER_DESCRIPTIONS[trigger_code]}：{detail}",
            denied_reason=None,
        )

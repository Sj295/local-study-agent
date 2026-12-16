"""Router v1 & v2: observable-event + semantic-support / low-retrieval-confidence escalation policy."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from local_study_agent.budget import BudgetLedger
from local_study_agent.config import RouterV2Config
from local_study_agent.schemas import AgentExecutionMode

# Observable Router v1 triggers (PR3)
TRIGGER_V1_STRUCTURED_INVALID = "v1_T1_structured_output_invalid"
TRIGGER_V1_TOOL_FAILED = "v1_T2_tool_call_or_arg_failed"
TRIGGER_V1_VALIDATION_FAILED = "v1_T3_validation_failed"

# Semantic & retrieval-confidence Router v2 triggers (PR4)
TRIGGER_V2_SUPPORT_UNSUPPORTED = "v2_T4_support_unsupported"
TRIGGER_V2_LOW_RETRIEVAL_CONFIDENCE = "v2_T5_low_retrieval_confidence"

V1_TRIGGER_DESCRIPTIONS: dict[str, str] = {
    TRIGGER_V1_STRUCTURED_INVALID: "触发器 1（结构化输出不合法，本地修复后仍失败）",
    TRIGGER_V1_TOOL_FAILED: "触发器 2（工具参数或计划调用非法，本地修复后仍失败）",
    TRIGGER_V1_VALIDATION_FAILED: "触发器 3（输出未满足可检验约束，如题量/天数/引用 ID 校验修复后仍失败）",
}

V2_TRIGGER_DESCRIPTIONS: dict[str, str] = {
    **V1_TRIGGER_DESCRIPTIONS,
    TRIGGER_V2_SUPPORT_UNSUPPORTED: "触发器 4（引用支持性校验判定“不支持”，本地改写检索或修复后仍不支持）",
    TRIGGER_V2_LOW_RETRIEVAL_CONFIDENCE: "触发器 5（检索置信度低于阈值且改写检索后仍低，综合推理任务升级云端）",
}

V1TriggerCode = Literal[
    "v1_T1_structured_output_invalid",
    "v1_T2_tool_call_or_arg_failed",
    "v1_T3_validation_failed",
]

V2TriggerCode = Literal[
    "v1_T1_structured_output_invalid",
    "v1_T2_tool_call_or_arg_failed",
    "v1_T3_validation_failed",
    "v2_T4_support_unsupported",
    "v2_T5_low_retrieval_confidence",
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


class RouterV2(RouterV1):
    """PR4 Router v2 extending v1 with semantic support (T4) and low-retrieval confidence (T5) triggers."""

    version: str = "v2"

    def __init__(self, config: RouterV2Config | None = None) -> None:
        self.v2_config = config or RouterV2Config()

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
        if trigger_code not in V2_TRIGGER_DESCRIPTIONS:
            return RoutingDecision(
                should_escalate=False,
                router_version=self.version,
                trigger_code=trigger_code,
                stage=stage,
                reason=detail,
                denied_reason="unsupported_trigger_for_v2",
            )
        if trigger_code == TRIGGER_V2_SUPPORT_UNSUPPORTED and not self.v2_config.enable_support_trigger:
            return RoutingDecision(
                should_escalate=False,
                router_version=self.version,
                trigger_code=trigger_code,
                stage=stage,
                reason=detail,
                denied_reason="support_trigger_disabled",
            )
        if (
            trigger_code == TRIGGER_V2_LOW_RETRIEVAL_CONFIDENCE
            and not self.v2_config.enable_low_retrieval_trigger
        ):
            return RoutingDecision(
                should_escalate=False,
                router_version=self.version,
                trigger_code=trigger_code,
                stage=stage,
                reason=detail,
                denied_reason="low_retrieval_trigger_disabled",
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
            reason=f"{V2_TRIGGER_DESCRIPTIONS[trigger_code]}：{detail}",
            denied_reason=None,
        )


def create_router(
    version: Literal["v1", "v2"] = "v1",
    router_v2_config: RouterV2Config | None = None,
) -> RouterV1:
    """Instantiate RouterV1 or RouterV2 strictly according to configuration."""
    if version == "v2":
        return RouterV2(config=router_v2_config)
    return RouterV1()

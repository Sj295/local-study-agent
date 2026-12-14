"""Unbypassable cloud API call & cost budget ledger (per-task and experiment-wide)."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from local_study_agent.config import CloudModelConfig, CloudPricingConfig
from local_study_agent.schemas import utc_now_iso

BudgetDenialCode = Literal[
    "cloud_disabled",
    "request_cap_reached",
    "zero_budget",
    "task_budget_exceeded",
    "experiment_budget_exceeded",
    "input_token_cap_exceeded",
]


class BudgetDenialError(RuntimeError):
    """Raised before any network request when cloud policy or budget caps disallow the call."""

    def __init__(self, reason_code: BudgetDenialCode, message: str) -> None:
        super().__init__(message)
        self.reason_code: BudgetDenialCode = reason_code


def estimate_tokens(text: str) -> int:
    """Conservative token estimator for mixed Chinese/English text (upper-bound skewed)."""
    if not text:
        return 1
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff" or "\u3000" <= ch <= "\u303f" or "\uff00" <= ch <= "\uffef")
    other = len(text) - cjk
    return max(1, int(cjk * 1.15 + other * 0.45) + 64)


def estimate_messages_tokens(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> int:
    total_chars_text = "\n".join(str(m.get("content", "")) for m in messages)
    est = estimate_tokens(total_chars_text) + len(messages) * 8
    if tools:
        est += estimate_tokens(str(tools))
    return est


@dataclass
class BudgetReservation:
    reservation_id: str
    task_id: str
    stage: str
    estimated_input_tokens: int
    max_output_tokens: int
    reserved_cost_cny: float
    cost_unknown: bool
    parent_reservation_id: str | None = None
    settled: bool = False


class BudgetLedgerEntry(BaseModel):
    reservation_id: str
    timestamp: str = Field(default_factory=utc_now_iso)
    task_id: str = ""
    stage: str = ""
    status: Literal[
        "settled",
        "timeout_conservative",
        "http_error_unbilled",
        "error_conservative",
    ]
    estimated_input_tokens: int
    max_output_tokens: int
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reserved_cost_cny: float = 0.0
    settled_cost_cny: float = 0.0
    cost_unknown: bool = False
    price_date: str = ""
    error: str | None = None


class ExperimentBudgetLedger:
    """Thread-safe shared experiment-level CNY cap across multiple tasks."""

    def __init__(
        self,
        *,
        max_cost_cny: float = 50.0,
        max_total_calls: int | None = None,
        pricing: CloudPricingConfig | None = None,
    ) -> None:
        self.max_cost_cny = max(0.0, float(max_cost_cny))
        self.max_total_calls = max_total_calls
        self.pricing = pricing or CloudPricingConfig()
        self._lock = threading.Lock()
        self._spent_cny: float = 0.0
        self._reserved: dict[str, float] = {}
        self._calls_used: int = 0
        self._entries: list[BudgetLedgerEntry] = []

    @property
    def spent_cny(self) -> float:
        with self._lock:
            return round(self._spent_cny, 6)

    @property
    def reserved_cny(self) -> float:
        with self._lock:
            return round(sum(self._reserved.values()), 6)

    @property
    def calls_used(self) -> int:
        with self._lock:
            return self._calls_used

    def can_afford(self, reserved_cost_cny: float, *, cost_unknown: bool) -> tuple[bool, str]:
        with self._lock:
            if self.max_total_calls is not None and self._calls_used >= self.max_total_calls:
                return False, f"已达实验总云端调用上限（{self.max_total_calls} 次）"
            if self.max_cost_cny <= 0.0:
                return False, "实验总预算上限为 ¥0.00，禁止发起云端调用"
            if not cost_unknown:
                projected = self._spent_cny + sum(self._reserved.values()) + reserved_cost_cny
                if projected > self.max_cost_cny + 1e-9:
                    return (
                        False,
                        f"超出实验总预算上限（已用 ¥{self._spent_cny:.4f} + 预留 ¥{reserved_cost_cny:.4f} > ¥{self.max_cost_cny:.2f}）",
                    )
            return True, ""

    def reserve(self, reserved_cost_cny: float, *, cost_unknown: bool) -> str:
        with self._lock:
            if self.max_total_calls is not None and self._calls_used >= self.max_total_calls:
                raise BudgetDenialError(
                    "experiment_budget_exceeded",
                    f"已达实验总云端调用上限（{self.max_total_calls} 次），禁止继续调用云端 API",
                )
            if self.max_cost_cny <= 0.0:
                raise BudgetDenialError(
                    "experiment_budget_exceeded",
                    "实验总预算为 ¥0.00，禁止发起云端请求",
                )
            if not cost_unknown:
                projected = self._spent_cny + sum(self._reserved.values()) + reserved_cost_cny
                if projected > self.max_cost_cny + 1e-9:
                    raise BudgetDenialError(
                        "experiment_budget_exceeded",
                        f"超出实验总预算上限（已用 ¥{self._spent_cny:.4f} + 预留 ¥{reserved_cost_cny:.4f} > ¥{self.max_cost_cny:.2f}）",
                    )
            rid = f"expres_{uuid4().hex[:10]}"
            self._reserved[rid] = 0.0 if cost_unknown else round(reserved_cost_cny, 6)
            self._calls_used += 1
            return rid

    def settle(self, parent_reservation_id: str, settled_cost_cny: float, entry: BudgetLedgerEntry) -> None:
        with self._lock:
            self._reserved.pop(parent_reservation_id, None)
            self._spent_cny = round(self._spent_cny + max(0.0, settled_cost_cny), 6)
            self._entries.append(entry)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            reserved_total = round(sum(self._reserved.values()), 6)
            remaining = round(max(0.0, self.max_cost_cny - self._spent_cny - reserved_total), 6)
            return {
                "max_experiment_budget_cny": self.max_cost_cny,
                "spent_cny": round(self._spent_cny, 6),
                "reserved_cny": reserved_total,
                "remaining_cny": remaining,
                "calls_used": self._calls_used,
                "max_total_calls": self.max_total_calls,
                "price_date": self.pricing.price_date,
                "entries_count": len(self._entries),
            }


class BudgetLedger:
    """Unbypassable per-task cloud budget ledger with pre-call reservation and conservative settlement."""

    def __init__(
        self,
        *,
        cloud_enabled: bool,
        max_cloud_calls: int,
        max_cost_cny: float,
        max_input_tokens_per_call: int = 6000,
        pricing: CloudPricingConfig | None = None,
        parent_ledger: ExperimentBudgetLedger | None = None,
        task_id: str = "",
    ) -> None:
        self.cloud_enabled = bool(cloud_enabled)
        self.max_cloud_calls = max(0, int(max_cloud_calls))
        self.max_cost_cny = max(0.0, float(max_cost_cny))
        self.max_input_tokens_per_call = max(128, int(max_input_tokens_per_call))
        self.pricing = pricing or CloudPricingConfig()
        self.parent_ledger = parent_ledger
        self.task_id = task_id

        self._lock = threading.Lock()
        self._calls_used: int = 0
        self._spent_cny: float = 0.0
        self._reserved: dict[str, float] = {}
        self._cost_unknown_seen: bool = False
        self._entries: list[BudgetLedgerEntry] = []

    @classmethod
    def from_cloud_config(
        cls,
        cfg: CloudModelConfig,
        *,
        max_cloud_calls_override: int | None = None,
        max_cost_cny_override: float | None = None,
        cloud_enabled_override: bool | None = None,
        parent_ledger: ExperimentBudgetLedger | None = None,
        task_id: str = "",
    ) -> "BudgetLedger":
        return cls(
            cloud_enabled=cfg.enabled if cloud_enabled_override is None else bool(cloud_enabled_override),
            max_cloud_calls=(
                cfg.max_requests_per_task
                if max_cloud_calls_override is None
                else int(max_cloud_calls_override)
            ),
            max_cost_cny=(
                cfg.max_budget_cny if max_cost_cny_override is None else float(max_cost_cny_override)
            ),
            max_input_tokens_per_call=cfg.max_input_tokens_per_call,
            pricing=cfg.pricing,
            parent_ledger=parent_ledger,
            task_id=task_id,
        )

    @property
    def calls_used(self) -> int:
        with self._lock:
            return self._calls_used

    @property
    def spent_cny(self) -> float:
        with self._lock:
            return round(self._spent_cny, 6)

    @property
    def reserved_cny(self) -> float:
        with self._lock:
            return round(sum(self._reserved.values()), 6)

    @property
    def cost_unknown(self) -> bool:
        with self._lock:
            return self._cost_unknown_seen or (not self.pricing.is_known)

    @property
    def entries(self) -> list[BudgetLedgerEntry]:
        with self._lock:
            return list(self._entries)

    def compute_cost(self, prompt_tokens: int, completion_tokens: int) -> tuple[float, bool]:
        """Compute CNY cost from token counts; returns (cost_cny, cost_unknown)."""
        if not self.pricing.is_known:
            return 0.0, True
        in_rate = float(self.pricing.input_per_1m_cny or 0.0)
        out_rate = float(self.pricing.output_per_1m_cny or 0.0)
        cost = (max(0, prompt_tokens) / 1_000_000.0) * in_rate + (
            max(0, completion_tokens) / 1_000_000.0
        ) * out_rate
        return round(cost, 6), False

    def can_afford(
        self,
        estimated_input_tokens: int,
        max_output_tokens: int,
    ) -> tuple[bool, BudgetDenialCode | None, str]:
        """Non-mutating check whether a cloud call is currently allowed."""
        with self._lock:
            if not self.cloud_enabled:
                return False, "cloud_disabled", "云端协同开关未开启，禁止发起云端请求"
            if self.max_cloud_calls <= 0 or self._calls_used >= self.max_cloud_calls:
                return (
                    False,
                    "request_cap_reached",
                    f"已达单任务云端调用次数上限（{self._calls_used}/{self.max_cloud_calls}）",
                )
            if self.max_cost_cny <= 0.0:
                return False, "zero_budget", "任务云端预算为 ¥0.00，禁止发起云端请求"
            if estimated_input_tokens > self.max_input_tokens_per_call:
                return (
                    False,
                    "input_token_cap_exceeded",
                    f"待发送云端上下文估算 {estimated_input_tokens} tokens，超过单次输入硬上限 {self.max_input_tokens_per_call}",
                )

            reserved_cost, unknown = self.compute_cost(estimated_input_tokens, max_output_tokens)
            if not unknown:
                projected = self._spent_cny + sum(self._reserved.values()) + reserved_cost
                if projected > self.max_cost_cny + 1e-9:
                    return (
                        False,
                        "task_budget_exceeded",
                        f"超出单任务云端预算上限（已用 ¥{self._spent_cny:.4f} + 预留 ¥{reserved_cost:.4f} > ¥{self.max_cost_cny:.2f}）",
                    )

            if self.parent_ledger is not None:
                ok_exp, exp_msg = self.parent_ledger.can_afford(reserved_cost, cost_unknown=unknown)
                if not ok_exp:
                    return False, "experiment_budget_exceeded", exp_msg

            return True, None, ""

    def reserve(
        self,
        *,
        stage: str,
        estimated_input_tokens: int,
        max_output_tokens: int,
        task_id: str = "",
    ) -> BudgetReservation:
        """Atomically verify policy + reserve worst-case cost and call slot BEFORE any HTTP call."""
        with self._lock:
            if not self.cloud_enabled:
                raise BudgetDenialError("cloud_disabled", "云端协同开关未开启，已拦截云端网络请求")
            if self.max_cloud_calls <= 0 or self._calls_used >= self.max_cloud_calls:
                raise BudgetDenialError(
                    "request_cap_reached",
                    f"已达单任务云端调用次数上限（{self._calls_used}/{self.max_cloud_calls}），不再发起云端请求",
                )
            if self.max_cost_cny <= 0.0:
                raise BudgetDenialError("zero_budget", "云端预算上限为 ¥0.00，已拦截云端网络请求")
            if estimated_input_tokens > self.max_input_tokens_per_call:
                raise BudgetDenialError(
                    "input_token_cap_exceeded",
                    f"估算输入 {estimated_input_tokens} tokens 超过单次硬上限 {self.max_input_tokens_per_call}",
                )

            reserved_cost, unknown = self.compute_cost(estimated_input_tokens, max_output_tokens)
            if not unknown:
                projected = self._spent_cny + sum(self._reserved.values()) + reserved_cost
                if projected > self.max_cost_cny + 1e-9:
                    raise BudgetDenialError(
                        "task_budget_exceeded",
                        f"超出单任务云端预算上限（已用 ¥{self._spent_cny:.4f} + 预留 ¥{reserved_cost:.4f} > ¥{self.max_cost_cny:.2f}）",
                    )

            parent_rid: str | None = None
            if self.parent_ledger is not None:
                parent_rid = self.parent_ledger.reserve(reserved_cost, cost_unknown=unknown)

            rid = f"res_{uuid4().hex[:10]}"
            self._calls_used += 1
            self._reserved[rid] = 0.0 if unknown else reserved_cost
            if unknown:
                self._cost_unknown_seen = True

            return BudgetReservation(
                reservation_id=rid,
                task_id=task_id or self.task_id,
                stage=stage,
                estimated_input_tokens=estimated_input_tokens,
                max_output_tokens=max_output_tokens,
                reserved_cost_cny=reserved_cost,
                cost_unknown=unknown,
                parent_reservation_id=parent_rid,
            )

    def settle(
        self,
        reservation: BudgetReservation,
        *,
        prompt_tokens: int | None,
        completion_tokens: int | None,
    ) -> tuple[float, bool]:
        """Settle actual token usage after response arrives; falls back to conservative cost if usage missing."""
        with self._lock:
            if reservation.settled:
                return 0.0, reservation.cost_unknown
            reservation.settled = True
            self._reserved.pop(reservation.reservation_id, None)

            if reservation.cost_unknown or not self.pricing.is_known:
                settled_cost = 0.0
                unknown = True
                self._cost_unknown_seen = True
            elif prompt_tokens is not None and completion_tokens is not None:
                settled_cost, unknown = self.compute_cost(prompt_tokens, completion_tokens)
            else:
                # API omitted token usage -> settle conservatively at pre-reserved worst-case cost
                settled_cost = reservation.reserved_cost_cny
                unknown = False

            self._spent_cny = round(self._spent_cny + settled_cost, 6)
            entry = BudgetLedgerEntry(
                reservation_id=reservation.reservation_id,
                task_id=reservation.task_id,
                stage=reservation.stage,
                status="settled",
                estimated_input_tokens=reservation.estimated_input_tokens,
                max_output_tokens=reservation.max_output_tokens,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                reserved_cost_cny=reservation.reserved_cost_cny,
                settled_cost_cny=settled_cost,
                cost_unknown=unknown,
                price_date=self.pricing.price_date,
            )
            self._entries.append(entry)
            if self.parent_ledger is not None and reservation.parent_reservation_id:
                self.parent_ledger.settle(reservation.parent_reservation_id, settled_cost, entry)
            return settled_cost, unknown

    def settle_timeout(
        self,
        reservation: BudgetReservation,
        *,
        error: str = "cloud request timeout",
    ) -> tuple[float, bool]:
        """Timeout settles at conservative pre-reserved cost and retains the consumed call count."""
        with self._lock:
            if reservation.settled:
                return 0.0, reservation.cost_unknown
            reservation.settled = True
            self._reserved.pop(reservation.reservation_id, None)

            settled_cost = 0.0 if reservation.cost_unknown else reservation.reserved_cost_cny
            self._spent_cny = round(self._spent_cny + settled_cost, 6)
            entry = BudgetLedgerEntry(
                reservation_id=reservation.reservation_id,
                task_id=reservation.task_id,
                stage=reservation.stage,
                status="timeout_conservative",
                estimated_input_tokens=reservation.estimated_input_tokens,
                max_output_tokens=reservation.max_output_tokens,
                reserved_cost_cny=reservation.reserved_cost_cny,
                settled_cost_cny=settled_cost,
                cost_unknown=reservation.cost_unknown,
                price_date=self.pricing.price_date,
                error=error,
            )
            self._entries.append(entry)
            if self.parent_ledger is not None and reservation.parent_reservation_id:
                self.parent_ledger.settle(reservation.parent_reservation_id, settled_cost, entry)
            return settled_cost, reservation.cost_unknown

    def settle_error(
        self,
        reservation: BudgetReservation,
        *,
        conservative_charge: bool = False,
        error: str = "",
    ) -> tuple[float, bool]:
        """Settle failed API request; call slot ALWAYS remains consumed so retries are strictly bounded."""
        with self._lock:
            if reservation.settled:
                return 0.0, reservation.cost_unknown
            reservation.settled = True
            self._reserved.pop(reservation.reservation_id, None)

            if conservative_charge and not reservation.cost_unknown:
                settled_cost = reservation.reserved_cost_cny
                status: Literal["http_error_unbilled", "error_conservative"] = "error_conservative"
            else:
                settled_cost = 0.0
                status = "http_error_unbilled"

            self._spent_cny = round(self._spent_cny + settled_cost, 6)
            entry = BudgetLedgerEntry(
                reservation_id=reservation.reservation_id,
                task_id=reservation.task_id,
                stage=reservation.stage,
                status=status,
                estimated_input_tokens=reservation.estimated_input_tokens,
                max_output_tokens=reservation.max_output_tokens,
                reserved_cost_cny=reservation.reserved_cost_cny,
                settled_cost_cny=settled_cost,
                cost_unknown=reservation.cost_unknown,
                price_date=self.pricing.price_date,
                error=error,
            )
            self._entries.append(entry)
            if self.parent_ledger is not None and reservation.parent_reservation_id:
                self.parent_ledger.settle(reservation.parent_reservation_id, settled_cost, entry)
            return settled_cost, reservation.cost_unknown

    def summary(self) -> dict[str, Any]:
        with self._lock:
            reserved_total = round(sum(self._reserved.values()), 6)
            remaining = round(max(0.0, self.max_cost_cny - self._spent_cny - reserved_total), 6)
            out: dict[str, Any] = {
                "cloud_enabled": self.cloud_enabled,
                "calls_used": self._calls_used,
                "max_cloud_calls": self.max_cloud_calls,
                "spent_cny": round(self._spent_cny, 6),
                "reserved_cny": reserved_total,
                "max_cost_cny": self.max_cost_cny,
                "remaining_cost_cny": remaining,
                "cost_unknown": self._cost_unknown_seen or (not self.pricing.is_known),
                "price_date": self.pricing.price_date,
                "pricing_source": self.pricing.pricing_source,
                "input_per_1m_cny": self.pricing.input_per_1m_cny,
                "output_per_1m_cny": self.pricing.output_per_1m_cny,
                "entries": [e.model_dump() for e in self._entries],
            }
            if self.parent_ledger is not None:
                out["experiment_budget"] = self.parent_ledger.summary()
            return out

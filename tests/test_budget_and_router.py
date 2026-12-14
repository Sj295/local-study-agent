"""Offline unit tests for PR3 BudgetLedger, ExperimentBudgetLedger, CloudOpenAIAdapter, and RouterV1."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from local_study_agent.agent.router import (
    TRIGGER_V1_STRUCTURED_INVALID,
    TRIGGER_V1_TOOL_FAILED,
    TRIGGER_V1_VALIDATION_FAILED,
    RouterV1,
)
from local_study_agent.budget import BudgetDenialError, BudgetLedger, ExperimentBudgetLedger
from local_study_agent.config import CloudModelConfig, CloudPricingConfig, load_config
from local_study_agent.models.cloud import CloudModelError, CloudOpenAIAdapter
from local_study_agent.models.ollama import ModelOutputValidationError
from local_study_agent.schemas import GroundedAnswerPayload

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_cloud_cfg(**overrides: Any) -> CloudModelConfig:
    base = CloudModelConfig(
        enabled=True,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        model_id="deepseek-v4.1-flash-1017",
        max_tokens=1000,
        max_requests_per_task=2,
        max_budget_cny=0.50,
        max_experiment_budget_cny=50.0,
        pricing=CloudPricingConfig(
            price_date="2026-12-08",
            input_per_1m_cny=2.0,
            output_per_1m_cny=8.0,
        ),
    )
    return base.model_copy(update=overrides)


def test_budget_ledger_blocks_zero_budget_and_disabled_before_network() -> None:
    network_hits = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        network_hits["count"] += 1
        return httpx.Response(200, json={})

    transport = httpx.MockTransport(handler)

    # 1. Disabled cloud -> blocked before HTTP
    disabled_cfg = _make_cloud_cfg(enabled=False)
    adapter_disabled = CloudOpenAIAdapter(disabled_cfg, api_key="sk-fake", transport=transport)
    with pytest.raises(CloudModelError) as exc_info:
        adapter_disabled.generate_result("请用 JSON 回答", schema_model=GroundedAnswerPayload)
    assert exc_info.value.error_code == "budget_denied"
    assert network_hits["count"] == 0

    # 2. Zero CNY budget -> blocked before HTTP
    zero_cfg = _make_cloud_cfg(enabled=True, max_budget_cny=0.0)
    adapter_zero = CloudOpenAIAdapter(zero_cfg, api_key="sk-fake", transport=transport)
    with pytest.raises(CloudModelError) as exc_info2:
        adapter_zero.generate_result("请用 JSON 回答", schema_model=GroundedAnswerPayload)
    assert exc_info2.value.error_code == "budget_denied"
    assert network_hits["count"] == 0

    # 3. Zero request cap -> blocked before HTTP
    zero_calls_cfg = _make_cloud_cfg(enabled=True, max_requests_per_task=0)
    adapter_zero_calls = CloudOpenAIAdapter(zero_calls_cfg, api_key="sk-fake", transport=transport)
    with pytest.raises(CloudModelError) as exc_info3:
        adapter_zero_calls.generate_result("请用 JSON 回答", schema_model=GroundedAnswerPayload)
    assert exc_info3.value.error_code == "budget_denied"
    assert network_hits["count"] == 0


def test_cloud_adapter_request_shape_settlement_and_truncation() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        finish = "length" if "TRUNCATE" in body["messages"][-1]["content"] else "stop"
        content = json.dumps(
            {
                "answer": "除以根号 d_k 可防止 softmax 梯度消失。",
                "cited_chunk_ids": ["doc__c0001"],
                "insufficient_evidence": False,
                "missing_info": "",
            },
            ensure_ascii=False,
        )
        return httpx.Response(
            200,
            json={
                "model": "deepseek-v4.1-flash-1017",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish}
                ],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500},
            },
        )

    cfg = _make_cloud_cfg()
    exp_ledger = ExperimentBudgetLedger(max_cost_cny=50.0, pricing=cfg.pricing)
    task_ledger = BudgetLedger.from_cloud_config(cfg, parent_ledger=exp_ledger, task_id="task_1")
    adapter = CloudOpenAIAdapter(cfg, api_key="sk-secret-abc", ledger=task_ledger, transport=httpx.MockTransport(handler))

    parsed, ev = adapter.generate_result("为什么除以根号 d_k？", schema_model=GroundedAnswerPayload, task_id="task_1")
    assert parsed.cited_chunk_ids == ["doc__c0001"]
    assert captured[0]["model"] == "deepseek-v4.1-flash-1017"
    assert captured[0]["enable_thinking"] is False
    assert captured[0]["response_format"] == {"type": "json_object"}
    assert "json" in captured[0]["messages"][-1]["content"].lower()

    # Exact pricing: 1000/1e6 * 2.0 + 500/1e6 * 8.0 = 0.002 + 0.004 = 0.006 CNY
    assert ev.cost_cny == pytest.approx(0.006, abs=1e-6)
    assert ev.metadata["price_date"] == "2026-12-08"
    assert ev.metadata["is_cloud"] is True
    assert task_ledger.spent_cny == pytest.approx(0.006, abs=1e-6)
    assert task_ledger.reserved_cny == 0.0
    assert exp_ledger.spent_cny == pytest.approx(0.006, abs=1e-6)
    assert "sk-secret-abc" not in ev.model_dump_json()

    # Second call triggers truncation detection (finish_reason=length)
    _, ev2 = adapter.generate_result("TRUNCATE test", schema_model=GroundedAnswerPayload, task_id="task_1")
    assert ev2.done_reason == "length"
    assert ev2.error is not None and "truncated" in ev2.error
    assert task_ledger.calls_used == 2

    # Third call exceeds max_requests_per_task=2 -> blocked before HTTP
    with pytest.raises(CloudModelError) as exc_cap:
        adapter.generate_result("third call", schema_model=GroundedAnswerPayload, task_id="task_1")
    assert exc_cap.value.error_code == "budget_denied"
    assert len(captured) == 2


def test_cloud_timeout_books_conservative_cost_and_http_error_consumes_call_count() -> None:
    secret = "sk-do-not-leak-9999"

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout(f"timeout with {secret}", request=request)

    cfg = _make_cloud_cfg(max_requests_per_task=2, max_budget_cny=0.50)
    ledger = BudgetLedger.from_cloud_config(cfg, task_id="t_timeout")
    adapter_to = CloudOpenAIAdapter(cfg, api_key=secret, ledger=ledger, transport=httpx.MockTransport(timeout_handler))

    with pytest.raises(CloudModelError) as exc_to:
        adapter_to.generate_result("超时测试", schema_model=GroundedAnswerPayload, task_id="t_timeout")

    assert exc_to.value.error_code == "timeout"
    assert secret not in str(exc_to.value)
    assert exc_to.value.event is not None and secret not in exc_to.value.event.model_dump_json()
    # Conservative pre-reserved cost MUST be charged to spent_cny, and reserved_cny cleared
    assert ledger.calls_used == 1
    assert ledger.spent_cny > 0.0
    assert ledger.reserved_cny == 0.0
    assert ledger.entries[0].status == "timeout_conservative"

    # HTTP 500 error still increments calls_used (counts against retry cap!)
    def err500_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text=f"upstream boom {secret}")

    adapter_500 = CloudOpenAIAdapter(cfg, api_key=secret, ledger=ledger, transport=httpx.MockTransport(err500_handler))
    spent_before = ledger.spent_cny
    with pytest.raises(CloudModelError) as exc_500:
        adapter_500.generate_result("500测试", schema_model=GroundedAnswerPayload, task_id="t_timeout")
    assert exc_500.value.error_code == "api_error"
    assert secret not in str(exc_500.value)
    assert ledger.calls_used == 2
    assert ledger.spent_cny == spent_before  # HTTP 500 unbilled, but call count IS consumed!

    # Now calls_used == 2 == max_requests_per_task -> 3rd call denied!
    with pytest.raises(CloudModelError) as exc_3:
        adapter_500.generate_result("3rd call", schema_model=GroundedAnswerPayload, task_id="t_timeout")
    assert exc_3.value.error_code == "budget_denied"


def test_unknown_pricing_uses_call_and_token_caps_and_marks_cost_unknown() -> None:
    def ok_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "custom-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": '{"answer":"ok","cited_chunk_ids":[],"insufficient_evidence":false,"missing_info":""}',
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 500, "completion_tokens": 100},
            },
        )

    unknown_pricing = CloudPricingConfig(price_date="2026-12-08", input_per_1m_cny=None, output_per_1m_cny=None)
    cfg = _make_cloud_cfg(
        pricing=unknown_pricing,
        max_requests_per_task=1,
        max_budget_cny=0.50,
        max_input_tokens_per_call=2000,
    )
    ledger = BudgetLedger.from_cloud_config(cfg, task_id="t_unknown")
    adapter = CloudOpenAIAdapter(cfg, api_key="sk-fake", ledger=ledger, transport=httpx.MockTransport(ok_handler))

    _, ev = adapter.generate_result("未知价格测试", schema_model=GroundedAnswerPayload)
    assert ev.cost_cny == 0.0
    assert ev.metadata["cost_unknown"] is True
    assert ledger.cost_unknown is True

    # Call cap (1) still strictly enforced!
    with pytest.raises(CloudModelError) as exc_cap:
        adapter.generate_result("第二次调用", schema_model=GroundedAnswerPayload)
    assert exc_cap.value.error_code == "budget_denied"

    # Zero budget still blocks even when pricing is unknown!
    zero_ledger = BudgetLedger(
        cloud_enabled=True,
        max_cloud_calls=2,
        max_cost_cny=0.0,
        pricing=unknown_pricing,
    )
    with pytest.raises(BudgetDenialError) as exc_zero:
        zero_ledger.reserve(stage="test", estimated_input_tokens=100, max_output_tokens=100)
    assert exc_zero.value.reason_code == "zero_budget"


def test_experiment_budget_cap_blocks_across_tasks_and_invalid_json_still_settles_cost() -> None:
    def bad_json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "deepseek-v4.1-flash-1017",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "not json at all"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 2000, "completion_tokens": 1000},
            },
        )

    cfg = _make_cloud_cfg(max_budget_cny=0.50, max_tokens=500)
    # Tight experiment cap: ¥0.015 (1st call reserves ~0.005, settles 0.012; 2nd call reserves ~0.005 -> 0.017 > 0.015 -> denied!)
    exp_ledger = ExperimentBudgetLedger(max_cost_cny=0.015, pricing=cfg.pricing)
    ledger1 = BudgetLedger.from_cloud_config(cfg, parent_ledger=exp_ledger, task_id="task_a")
    adapter = CloudOpenAIAdapter(cfg, api_key="sk-fake", transport=httpx.MockTransport(bad_json_handler))

    with pytest.raises(ModelOutputValidationError) as exc_val:
        adapter.generate_result("bad json", schema_model=GroundedAnswerPayload, ledger=ledger1)
    assert exc_val.value.event is not None
    # 2000/1e6 * 2.0 + 1000/1e6 * 8.0 = 0.004 + 0.008 = 0.012 CNY settled despite parse error!
    assert exc_val.value.event.cost_cny == pytest.approx(0.012, abs=1e-6)
    assert exp_ledger.spent_cny == pytest.approx(0.012, abs=1e-6)

    # Next task shares the same exp_ledger -> cannot exceed ¥0.015 total!
    ledger2 = BudgetLedger.from_cloud_config(cfg, parent_ledger=exp_ledger, task_id="task_b")
    with pytest.raises(CloudModelError) as exc_exp:
        adapter.generate_result("second task", schema_model=GroundedAnswerPayload, ledger=ledger2)
    assert exc_exp.value.error_code == "budget_denied"
    assert "实验总预算" in str(exc_exp.value)


def test_router_v1_decision_rules() -> None:
    router = RouterV1()
    cfg = _make_cloud_cfg(enabled=True, max_requests_per_task=2, max_budget_cny=0.50)
    ledger_ok = BudgetLedger.from_cloud_config(cfg)
    ledger_disabled = BudgetLedger.from_cloud_config(_make_cloud_cfg(enabled=False))

    # local mode never escalates
    d_local = router.decide_escalation(
        mode="local",
        trigger_code=TRIGGER_V1_VALIDATION_FAILED,
        stage="validating_result",
        detail="invalid citation",
        cloud_adapter_available=True,
        ledger=ledger_ok,
        estimated_input_tokens=500,
        max_output_tokens=1000,
    )
    assert d_local.should_escalate is False
    assert d_local.denied_reason == "mode_local"

    # disabled cloud denies
    d_off = router.decide_escalation(
        mode="hybrid",
        trigger_code=TRIGGER_V1_STRUCTURED_INVALID,
        stage="generating",
        detail="json error",
        cloud_adapter_available=True,
        ledger=ledger_disabled,
        estimated_input_tokens=500,
        max_output_tokens=1000,
    )
    assert d_off.should_escalate is False
    assert d_off.denied_reason == "cloud_disabled"

    # valid T1/T2/T3 in hybrid mode with budget allowed
    for trig in (TRIGGER_V1_STRUCTURED_INVALID, TRIGGER_V1_TOOL_FAILED, TRIGGER_V1_VALIDATION_FAILED):
        dec = router.decide_escalation(
            mode="hybrid",
            trigger_code=trig,
            stage="test",
            detail="failed after local repair",
            cloud_adapter_available=True,
            ledger=ledger_ok,
            estimated_input_tokens=500,
            max_output_tokens=1000,
        )
        assert dec.should_escalate is True
        assert dec.trigger_code == trig


def test_safe_dict_never_leaks_dashscope_key(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "sk-dashscope-super-secret-xyz"
    monkeypatch.delenv("CLOUD_API_KEY", raising=False)
    monkeypatch.setenv("DASHSCOPE_API_KEY", secret)
    cfg = load_config("configs/default.yaml", project_root=PROJECT_ROOT, load_env=False)
    safe = cfg.safe_dict()
    assert secret not in json.dumps(safe, ensure_ascii=False)
    assert safe["cloud_model"]["api_key_configured"] is True
    assert safe["cloud_model"]["enabled"] is False
    assert safe["cloud_model"]["model_id"] == "deepseek-v4.1-flash-1017"
    assert safe["cloud_model"]["pricing"]["price_date"] == "2026-12-08"

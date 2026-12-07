"""Tests for YAML config profile switching, secret safety, and Pydantic schemas."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from local_study_agent.config import load_config
from local_study_agent.schemas import (
    Chunk,
    Document,
    Evidence,
    RunEvent,
    Step,
    StructuredPlan,
    Task,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_config_profile_switching() -> None:
    default_cfg = load_config("configs/default.yaml", project_root=PROJECT_ROOT, load_env=False)
    fast_cfg = load_config("configs/fast_4b.yaml", project_root=PROJECT_ROOT, load_env=False)

    assert default_cfg.profile == "default"
    assert default_cfg.local_model.model_name == "qwen3:8b"
    assert default_cfg.cloud_model.enabled is False

    assert fast_cfg.profile == "fast_4b"
    assert fast_cfg.local_model.model_name == "qwen3:4b"
    assert fast_cfg.embedding.model_name == default_cfg.embedding.model_name
    assert fast_cfg.cloud_model.enabled is False


def test_safe_dict_never_leaks_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    secret_value = "sk-test-super-secret-value-12345"
    monkeypatch.setenv("CLOUD_API_KEY", secret_value)
    cfg = load_config("configs/default.yaml", project_root=PROJECT_ROOT, load_env=False)
    safe = cfg.safe_dict()
    serialized = str(safe)

    assert secret_value not in serialized
    assert safe["cloud_model"]["api_key_configured"] is True


def test_core_schemas_validation() -> None:
    doc = Document(
        doc_id="demo_01",
        title="注意力机制讲义",
        file_hash="a" * 64,
        source="local",
        file_format="md",
        source_path="/tmp/demo.md",
        char_count=120,
        chunk_count=1,
    )
    chunk = Chunk(
        chunk_id="demo_01__c0000",
        doc_id=doc.doc_id,
        doc_title=doc.title,
        chunk_index=0,
        location="第一章 (段落1)",
        section="第一章",
        paragraph_index=1,
        text="自注意力通过 QKV 计算权重。",
        char_count=15,
        token_count=12,
        text_hash="b" * 16,
    )
    task = Task(goal="总结注意力机制")
    step = Step(task_id=task.task_id, step_index=1, tool_name="search_documents", arguments={"query": "注意力"})
    ev = Evidence(
        chunk_id=chunk.chunk_id,
        doc_id=doc.doc_id,
        doc_title=doc.title,
        location=chunk.location,
        quote=chunk.text,
        score=0.88,
    )
    event = RunEvent(task_id=task.task_id, stage="retrieve", model_id="bge", latency_ms=12.5)
    plan = StructuredPlan(
        goal_summary="总结注意力机制",
        steps=[{"step_index": 1, "action": "检索讲义", "tool_name": "search_documents"}],
    )

    assert step.status == "pending"
    assert ev.chunk_id == chunk.chunk_id
    assert event.cost_cny == 0.0
    assert len(plan.steps) == 1

    with pytest.raises(ValidationError):
        Task(goal="")

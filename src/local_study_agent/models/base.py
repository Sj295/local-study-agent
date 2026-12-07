"""Unified ModelAdapter protocol for local and future cloud model providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, TypeVar

from pydantic import BaseModel

from local_study_agent.schemas import RunEvent, StructuredPlan, ToolSelection

TModel = TypeVar("TModel", bound=BaseModel)


class ModelAdapter(ABC):
    """Uniform interface supporting structured planning, tool selection, and grounded generation."""

    model_id: str

    @abstractmethod
    def generate_plan(
        self,
        goal: str,
        *,
        available_tools: list[str],
        context_hint: str = "",
        task_id: str = "",
    ) -> tuple[StructuredPlan, RunEvent]:
        """Generate a validated multi-step StructuredPlan."""

    @abstractmethod
    def select_tool(
        self,
        instruction: str,
        *,
        tools: list[dict[str, Any]],
        system_prompt: str | None = None,
        task_id: str = "",
    ) -> tuple[ToolSelection, RunEvent]:
        """Select a tool call with structured arguments."""

    @abstractmethod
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
        """Generate and validate a Pydantic-structured result."""

    def unload(self) -> None:
        return None

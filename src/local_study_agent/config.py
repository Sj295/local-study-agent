"""Configuration management with YAML profiles and safe env overrides."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


def resolve_cloud_api_key() -> str:
    """Resolve cloud API key from environment without ever storing it in AppConfig."""
    for env_name in ("CLOUD_API_KEY", "DASHSCOPE_API_KEY"):
        val = os.getenv(env_name, "").strip()
        if val:
            return val
    return ""


class PathsConfig(BaseModel):
    db_path: str = "runs/library.db"
    index_dir: str = "runs/index"
    export_dir: str = "runs/exports"
    runs_dir: str = "runs"
    sample_dir: str = "data/sample"
    corpus_dir: str = "data/corpus"


class LocalModelConfig(BaseModel):
    provider: str = "ollama"
    base_url: str = "http://127.0.0.1:11435"
    model_name: str = "qwen3:8b"
    expected_digest: str = "500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41"
    fallback_model_name: str = "qwen3:4b"
    fallback_expected_digest: str = "359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7"
    num_ctx: int = Field(default=4096, ge=512, le=32768)
    num_predict: int = Field(default=768, ge=32, le=4096)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    seed: int = 42
    think: bool = False
    keep_alive: str = "5m"
    timeout_seconds: int = Field(default=240, ge=5)
    unload_after_batch: bool = True


class CloudPricingConfig(BaseModel):
    """Recorded pricing table with explicit date; None rates mark cost_unknown=True."""

    price_date: str = "2026-12-08"
    currency: str = "CNY"
    pricing_source: str = (
        "阿里云百炼（DashScope）deepseek-v4.1-flash-1017 忙时保守按量标准价"
        "（缓存未命中：输入 ¥2.00/百万 tokens，输出 ¥8.00/百万 tokens；闲时 5 折）"
    )
    input_per_1m_cny: float | None = Field(default=2.0, ge=0.0)
    output_per_1m_cny: float | None = Field(default=8.0, ge=0.0)

    @property
    def is_known(self) -> bool:
        return self.input_per_1m_cny is not None and self.output_per_1m_cny is not None


class CloudModelConfig(BaseModel):
    enabled: bool = False
    provider: str = "dashscope-openai-compatible"
    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    model_id: str = "deepseek-v4.1-flash-1017"
    api_version: str = "openai-chat-completions-v1"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    seed: int = 42
    enable_thinking: bool = False
    max_tokens: int = Field(default=1500, ge=64, le=8192)
    timeout_seconds: int = Field(default=60, ge=5, le=300)
    max_requests_per_task: int = Field(default=2, ge=0, le=20)
    max_cloud_mode_requests_per_task: int = Field(default=10, ge=0, le=30)
    max_budget_cny: float = Field(default=0.50, ge=0.0)
    max_experiment_budget_cny: float = Field(default=50.0, ge=0.0)
    max_input_tokens_per_call: int = Field(default=6000, ge=256, le=32768)
    max_context_chunks_to_cloud: int = Field(default=6, ge=1, le=12)
    router_version: Literal["v1", "v2"] = "v1"
    pricing: CloudPricingConfig = Field(default_factory=CloudPricingConfig)


class EmbeddingConfig(BaseModel):
    backend: str = "bge"  # "bge" or "hash" (deterministic offline fallback for unit tests)
    model_name: str = "BAAI/bge-small-zh-v1.5"
    device: str = "cpu"
    normalize: bool = True
    max_tokens: int = Field(default=512, ge=32)
    batch_size: int = Field(default=32, ge=1)
    query_instruction: str = "为这个句子生成表示以用于检索相关文章："
    unload_after_embed: bool = True


class IngestConfig(BaseModel):
    chunk_size_chars: int = Field(default=420, ge=80, le=2000)
    chunk_overlap_chars: int = Field(default=60, ge=0, le=500)
    min_chunk_chars: int = Field(default=40, ge=1)
    min_pdf_chars_per_page: int = Field(default=25, ge=1)
    max_chunk_tokens: int = Field(default=480, ge=64, le=512)


class RetrievalConfig(BaseModel):
    top_k: int = Field(default=5, ge=1, le=50)
    min_score_threshold: float = Field(default=0.35, ge=-1.0, le=1.0)


class RAGConfig(BaseModel):
    max_context_chunks: int = Field(default=5, ge=1, le=20)
    max_chunk_chars_in_prompt: int = Field(default=900, ge=100)
    require_citations: bool = True


class AgentConfig(BaseModel):
    max_steps: int = Field(default=8, ge=1, le=20)
    max_retries_per_step: int = Field(default=1, ge=0, le=3)
    max_model_calls: int = Field(default=12, ge=1, le=30)
    max_search_rounds: int = Field(default=3, ge=1, le=5)
    max_context_chunks: int = Field(default=8, ge=1, le=20)
    max_chunk_chars_in_prompt: int = Field(default=600, ge=100)
    default_top_k: int = Field(default=5, ge=1, le=10)
    generation_num_predict: int = Field(default=1200, ge=256, le=2048)
    export_by_default: bool = True
    enable_repair: bool = True


class SupportCheckConfig(BaseModel):
    """Configuration for PR4 citation-support checker (check_support)."""

    enabled: bool = False  # Off by default in v1/local baseline; auto-enabled when router_version == "v2"
    backend: Literal["local_llm"] = "local_llm"
    mode: Literal["single", "batch"] = "single"
    max_claims_per_task: int = Field(default=3, ge=1, le=8)
    max_chunk_chars_per_claim: int = Field(default=650, ge=200, le=2000)
    num_predict: int = Field(default=256, ge=64, le=1024)
    treat_uncertain_as_failure: bool = False


class RouterV2Config(BaseModel):
    """Configuration for PR4 Router v2 triggers (semantic support + low retrieval confidence)."""

    low_retrieval_score_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    enable_support_trigger: bool = True
    enable_low_retrieval_trigger: bool = True
    synthesis_task_types: list[str] = Field(
        default_factory=lambda: [
            "cross_doc_compare",
            "review_outline",
            "quiz_generation",
            "constrained_plan",
        ]
    )


class AppConfig(BaseModel):
    profile: str = "default"
    project_root: str = "."
    paths: PathsConfig = Field(default_factory=PathsConfig)
    local_model: LocalModelConfig = Field(default_factory=LocalModelConfig)
    cloud_model: CloudModelConfig = Field(default_factory=CloudModelConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    rag: RAGConfig = Field(default_factory=RAGConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    support_check: SupportCheckConfig = Field(default_factory=SupportCheckConfig)
    router_v2: RouterV2Config = Field(default_factory=RouterV2Config)

    def resolve_path(self, rel_or_abs: str) -> Path:
        p = Path(rel_or_abs)
        if p.is_absolute():
            return p
        return (Path(self.project_root) / p).resolve()

    def safe_dict(self) -> dict[str, Any]:
        """Return a serializable config dict guaranteed not to contain secrets."""
        data = self.model_dump()
        data["cloud_model"]["api_key_configured"] = bool(resolve_cloud_api_key())
        return data


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def _load_yaml_with_inheritance(config_path: Path, project_root: Path) -> dict[str, Any]:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    base_rel = raw.pop("base_config", None)
    if base_rel:
        base_path = Path(base_rel)
        if not base_path.is_absolute():
            base_path = (project_root / base_path).resolve()
        base_raw = _load_yaml_with_inheritance(base_path, project_root)
        return _deep_merge(base_raw, raw)
    return raw


def load_static_config(
    config_path: str | Path,
    *,
    project_root: Path | None = None,
) -> AppConfig:
    """Load YAML config strictly from disk without .env or shell environment overrides."""
    root = (project_root or Path.cwd()).resolve()
    chosen_path = Path(config_path)
    if not chosen_path.is_absolute():
        chosen_path = (root / chosen_path).resolve()
    raw: dict[str, Any] = {}
    if chosen_path.exists():
        raw = _load_yaml_with_inheritance(chosen_path, root)
    raw["project_root"] = str(root)
    return AppConfig.model_validate(raw)


def load_config(
    config_path: str | Path | None = None,
    *,
    project_root: Path | None = None,
    load_env: bool = True,
) -> AppConfig:
    """Load YAML config with optional profile inheritance and safe env overrides."""
    root = (project_root or Path.cwd()).resolve()
    if load_env:
        env_file = root / ".env"
        if env_file.exists():
            load_dotenv(env_file, override=False)

    chosen = config_path or os.getenv("LSA_CONFIG") or (root / "configs" / "default.yaml")
    chosen_path = Path(chosen)
    if not chosen_path.is_absolute():
        chosen_path = (root / chosen_path).resolve()

    raw: dict[str, Any] = {}
    if chosen_path.exists():
        raw = _load_yaml_with_inheritance(chosen_path, root)

    # Apply safe runtime env overrides (never store raw API key in AppConfig)
    ollama_host = os.getenv("OLLAMA_HOST", "").strip()
    if ollama_host:
        if not ollama_host.startswith(("http://", "https://")):
            ollama_host = f"http://{ollama_host}"
        raw.setdefault("local_model", {})["base_url"] = ollama_host

    cloud_enabled_env = os.getenv("CLOUD_API_ENABLED", "").strip().lower()
    if cloud_enabled_env in {"true", "1", "yes"}:
        raw.setdefault("cloud_model", {})["enabled"] = True
    elif cloud_enabled_env in {"false", "0", "no"}:
        raw.setdefault("cloud_model", {})["enabled"] = False

    cloud_base_url = os.getenv("CLOUD_API_BASE_URL", "").strip()
    if cloud_base_url:
        raw.setdefault("cloud_model", {})["base_url"] = cloud_base_url

    cloud_model_id = os.getenv("CLOUD_MODEL_ID", "").strip()
    if cloud_model_id:
        raw.setdefault("cloud_model", {})["model_id"] = cloud_model_id

    cloud_max_req = os.getenv("CLOUD_MAX_REQUESTS_PER_TASK", "").strip()
    if cloud_max_req.isdigit():
        raw.setdefault("cloud_model", {})["max_requests_per_task"] = int(cloud_max_req)

    cloud_max_budget = os.getenv("CLOUD_MAX_BUDGET_CNY", "").strip()
    if cloud_max_budget:
        try:
            raw.setdefault("cloud_model", {})["max_budget_cny"] = float(cloud_max_budget)
        except ValueError:
            pass

    cloud_exp_budget = os.getenv("CLOUD_MAX_EXPERIMENT_BUDGET_CNY", "").strip()
    if cloud_exp_budget:
        try:
            raw.setdefault("cloud_model", {})["max_experiment_budget_cny"] = float(cloud_exp_budget)
        except ValueError:
            pass

    cloud_thinking_env = os.getenv("CLOUD_ENABLE_THINKING", "").strip().lower()
    if cloud_thinking_env in {"true", "1", "yes"}:
        raw.setdefault("cloud_model", {})["enable_thinking"] = True
    elif cloud_thinking_env in {"false", "0", "no"}:
        raw.setdefault("cloud_model", {})["enable_thinking"] = False

    cloud_router_env = os.getenv("CLOUD_ROUTER_VERSION", "").strip().lower()
    if cloud_router_env in {"v1", "v2"}:
        raw.setdefault("cloud_model", {})["router_version"] = cloud_router_env

    raw["project_root"] = str(root)
    return AppConfig.model_validate(raw)

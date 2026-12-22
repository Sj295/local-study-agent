"""Deterministic experiment configuration freezing and verification (PR4 -> PR5)."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from local_study_agent.agent.state_machine import get_agent_prompt_templates
from local_study_agent.config import load_static_config
from local_study_agent.tools.registry import TOOL_ALLOWLIST

DEFAULT_FROZEN_YAML_REL = "configs/frozen_pr5.yaml"
DEFAULT_MANIFEST_REL = "configs/frozen_experiment_manifest.json"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _sha256_canonical_json(obj: Any) -> str:
    canonical = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return _sha256_bytes(canonical)


def _portable_default_config_dict(project_root: Path) -> dict[str, Any]:
    """Load checked-in configs/default.yaml without .env, shell env vars, or api_key_configured."""
    cfg = load_static_config("configs/default.yaml", project_root=project_root)
    data = cfg.model_dump()
    data.pop("project_root", None)
    return data


def compute_frozen_experiment_snapshot(
    project_root: Path,
    *,
    frozen_yaml_rel: str = DEFAULT_FROZEN_YAML_REL,
) -> dict[str, Any]:
    """Compute a deterministic, portable snapshot of all frozen PR5 experiment artifacts and hashes."""
    root = project_root.resolve()
    frozen_yaml_path = root / frozen_yaml_rel
    if not frozen_yaml_path.exists():
        raise FileNotFoundError(f"Frozen PR5 config not found: {frozen_yaml_path}")

    frozen_spec = yaml.safe_load(frozen_yaml_path.read_text(encoding="utf-8")) or {}
    prompt_templates = get_agent_prompt_templates()
    prompt_hashes = {k: _sha256_bytes(v.encode("utf-8")) for k, v in sorted(prompt_templates.items())}
    prompts_bundle_sha256 = _sha256_canonical_json(prompt_templates)

    rag_path = root / "src" / "local_study_agent" / "agent" / "rag.py"
    default_yaml_path = root / "configs" / "default.yaml"
    eval_yaml_path = root / "configs" / "eval.yaml"
    corpus_manifest_path = root / "data" / "manifests" / "corpus_manifest.json"
    dev_path = root / "benchmarks" / "dev_tasks_30.json"
    support_path = root / "benchmarks" / "support_eval_dev_100.json"
    test_path = root / "benchmarks" / "test_tasks_60.json"

    file_hashes = {
        "configs/frozen_pr5.yaml": _sha256_file(frozen_yaml_path),
        "configs/default.yaml": _sha256_file(default_yaml_path),
        "configs/eval.yaml": _sha256_file(eval_yaml_path),
        "src/local_study_agent/agent/rag.py": _sha256_file(rag_path),
    }
    dataset_hashes = {
        "data/manifests/corpus_manifest.json": _sha256_file(corpus_manifest_path),
        "benchmarks/dev_tasks_30.json": _sha256_file(dev_path),
        "benchmarks/support_eval_dev_100.json": _sha256_file(support_path),
        "benchmarks/test_tasks_60.json": _sha256_file(test_path),
    }

    runtime_defaults = _portable_default_config_dict(root)
    tool_allowlist = list(TOOL_ALLOWLIST)

    core_payload = {
        "freeze_version": str(frozen_spec.get("freeze_version", "v0.4-pr5-frozen")),
        "frozen_pr5_spec": frozen_spec,
        "runtime_defaults": runtime_defaults,
        "tool_allowlist": tool_allowlist,
        "prompt_templates": prompt_templates,
        "file_hashes": file_hashes,
        "dataset_hashes": dataset_hashes,
    }
    portable_config_sha256 = _sha256_canonical_json(core_payload)

    # Legacy PR4 manifest compatibility: v0.4 serialized safe_dict() with api_key_configured=True.
    legacy_payload = copy.deepcopy(core_payload)
    legacy_payload["runtime_defaults"]["cloud_model"]["api_key_configured"] = True
    legacy_pr4_config_sha256 = _sha256_canonical_json(legacy_payload)

    return {
        "freeze_version": core_payload["freeze_version"],
        "frozen_at_stage": str(frozen_spec.get("frozen_at_stage", "PR4")),
        "frozen_date": str(frozen_spec.get("frozen_date", "")),
        "frozen_config_sha256": portable_config_sha256,
        "portable_config_sha256": portable_config_sha256,
        "legacy_pr4_config_sha256": legacy_pr4_config_sha256,
        "prompt_templates_sha256": prompts_bundle_sha256,
        "prompt_template_hashes": prompt_hashes,
        "tool_allowlist": tool_allowlist,
        "file_hashes": file_hashes,
        "dataset_hashes": dataset_hashes,
        "key_parameters": {
            "local_model": frozen_spec.get("models", {}).get("local_main", {}).get("model_name"),
            "local_model_digest": frozen_spec.get("models", {}).get("local_main", {}).get("expected_digest"),
            "cloud_model_id": frozen_spec.get("models", {}).get("cloud", {}).get("model_id"),
            "cloud_price_date": frozen_spec.get("models", {}).get("cloud", {}).get("pricing", {}).get("price_date"),
            "embedding_model": frozen_spec.get("models", {}).get("embedding", {}).get("model_name"),
            "chunk_size_chars": frozen_spec.get("retrieval", {}).get("chunk_size_chars"),
            "chunk_overlap_chars": frozen_spec.get("retrieval", {}).get("chunk_overlap_chars"),
            "top_k": frozen_spec.get("retrieval", {}).get("top_k"),
            "min_score_threshold": frozen_spec.get("retrieval", {}).get("min_score_threshold"),
            "bm25_hybrid_enabled": frozen_spec.get("retrieval", {}).get("bm25_hybrid_enabled"),
            "support_check_mode": frozen_spec.get("support_check", {}).get("mode"),
            "support_max_claims_per_task": frozen_spec.get("support_check", {}).get("max_claims_per_task"),
            "router_v2_low_retrieval_threshold": frozen_spec.get("router_v2", {}).get("low_retrieval_score_threshold"),
            "max_steps": frozen_spec.get("agent", {}).get("max_steps"),
            "max_retries_per_step": frozen_spec.get("agent", {}).get("max_retries_per_step"),
            "max_model_calls": frozen_spec.get("agent", {}).get("max_model_calls"),
            "hybrid_max_cloud_calls_per_task": frozen_spec.get("budgets", {}).get("hybrid_max_cloud_calls_per_task"),
            "max_task_budget_cny": frozen_spec.get("budgets", {}).get("max_task_budget_cny"),
            "max_experiment_budget_cny": frozen_spec.get("budgets", {}).get("max_experiment_budget_cny"),
        },
        "prompt_templates": prompt_templates,
    }


def write_frozen_manifest(
    project_root: Path,
    *,
    frozen_yaml_rel: str = DEFAULT_FROZEN_YAML_REL,
    manifest_rel: str = DEFAULT_MANIFEST_REL,
) -> tuple[Path, dict[str, Any]]:
    snapshot = compute_frozen_experiment_snapshot(project_root, frozen_yaml_rel=frozen_yaml_rel)
    out_path = (project_root.resolve() / manifest_rel).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out_path, snapshot


def verify_frozen_manifest(
    project_root: Path,
    *,
    frozen_yaml_rel: str = DEFAULT_FROZEN_YAML_REL,
    manifest_rel: str = DEFAULT_MANIFEST_REL,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Verify configs/frozen_experiment_manifest.json matches live config, prompts, and datasets."""
    root = project_root.resolve()
    manifest_path = (root / manifest_rel).resolve()
    live = compute_frozen_experiment_snapshot(root, frozen_yaml_rel=frozen_yaml_rel)

    if not manifest_path.exists():
        return False, [f"Frozen manifest missing: {manifest_path}"], live

    recorded = json.loads(manifest_path.read_text(encoding="utf-8"))
    mismatches: list[str] = []

    recorded_hash = recorded.get("frozen_config_sha256")
    valid_hashes = {live["portable_config_sha256"]}
    if "portable_config_sha256" not in recorded:
        valid_hashes.add(live["legacy_pr4_config_sha256"])
    if recorded_hash not in valid_hashes:
        mismatches.append(
            f"frozen_config_sha256 mismatch: recorded={recorded_hash} != live={live['portable_config_sha256']}"
        )
    elif recorded_hash == live["legacy_pr4_config_sha256"]:
        # Preserve exact recorded PR4/PR5 manifest hash for checkpoint continuity.
        live["frozen_config_sha256"] = recorded_hash
    if recorded.get("prompt_templates_sha256") != live["prompt_templates_sha256"]:
        mismatches.append(
            f"prompt_templates_sha256 mismatch: recorded={recorded.get('prompt_templates_sha256')} != live={live['prompt_templates_sha256']}"
        )
    for k, live_h in live["file_hashes"].items():
        if recorded.get("file_hashes", {}).get(k) != live_h:
            mismatches.append(f"file hash mismatch for {k}")
    for k, live_h in live["dataset_hashes"].items():
        if recorded.get("dataset_hashes", {}).get(k) != live_h:
            mismatches.append(f"dataset hash mismatch for {k}")

    # Cross-check frozen_pr5.yaml consistency with static configs/default.yaml runtime parameters
    cfg = load_static_config("configs/default.yaml", project_root=root)
    kp = live["key_parameters"]
    if kp["local_model"] != cfg.local_model.model_name or kp["local_model_digest"] != cfg.local_model.expected_digest:
        mismatches.append("frozen_pr5.yaml local_model/digest differs from configs/default.yaml")
    if kp["cloud_model_id"] != cfg.cloud_model.model_id or kp["cloud_price_date"] != cfg.cloud_model.pricing.price_date:
        mismatches.append("frozen_pr5.yaml cloud_model/price_date differs from configs/default.yaml")
    if kp["chunk_size_chars"] != cfg.ingest.chunk_size_chars or kp["chunk_overlap_chars"] != cfg.ingest.chunk_overlap_chars:
        mismatches.append("frozen_pr5.yaml chunking differs from configs/default.yaml")
    if kp["top_k"] != cfg.retrieval.top_k or kp["min_score_threshold"] != cfg.retrieval.min_score_threshold:
        mismatches.append("frozen_pr5.yaml retrieval params differ from configs/default.yaml")
    if kp["support_check_mode"] != cfg.support_check.mode or kp["support_max_claims_per_task"] != cfg.support_check.max_claims_per_task:
        mismatches.append("frozen_pr5.yaml support_check params differ from configs/default.yaml")
    if kp["router_v2_low_retrieval_threshold"] != cfg.router_v2.low_retrieval_score_threshold:
        mismatches.append("frozen_pr5.yaml router_v2 threshold differs from configs/default.yaml")

    return len(mismatches) == 0, mismatches, live

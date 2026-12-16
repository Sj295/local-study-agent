"""Environment, hardware, Ollama digest, cloud config, and storage diagnostic script."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

from local_study_agent.config import load_config
from local_study_agent.freeze import verify_frozen_manifest
from local_study_agent.models.cloud import CloudOpenAIAdapter
from local_study_agent.models.ollama import OllamaAdapter
from local_study_agent.retrieval.index import VectorIndex
from local_study_agent.storage.sqlite_store import SQLiteStore


def _cmd_out(cmd: list[str]) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=5)
        return proc.stdout.strip()
    except Exception:
        return ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose LocalStudyAgent runtime environment.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument(
        "--check-cloud",
        action="store_true",
        help="Optionally perform a minimal cloud API connectivity probe (requires CLOUD_API_KEY).",
    )
    parser.add_argument("--json", action="store_true", help="Output raw JSON report.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    cfg = load_config(args.config, project_root=project_root)

    mem_bytes_raw = _cmd_out(["sysctl", "-n", "hw.memsize"])
    mem_gib = round(int(mem_bytes_raw) / (1024**3), 2) if mem_bytes_raw.isdigit() else None
    cpu_brand = _cmd_out(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor()

    # Check Ollama
    ollama_info: dict
    try:
        adapter = OllamaAdapter(cfg.local_model)
        ollama_info = adapter.health_check()
    except Exception as exc:
        ollama_info = {
            "reachable": False,
            "base_url": cfg.local_model.base_url,
            "model_name": cfg.local_model.model_name,
            "error": str(exc),
            "hint": "请先运行 ./scripts/start_local_model.sh 启动本地 Ollama 服务。",
        }

    # Check cloud config safely (offline unless --check-cloud is passed)
    cloud_cfg_for_check = cfg.cloud_model.model_copy(deep=True)
    if args.check_cloud:
        cloud_cfg_for_check.enabled = True
    cloud_adapter = CloudOpenAIAdapter(cloud_cfg_for_check)
    cloud_info = cloud_adapter.health_check(probe=args.check_cloud)
    cloud_info["default_enabled"] = cfg.cloud_model.enabled

    # Check local storage & vector index
    db_path = cfg.resolve_path(cfg.paths.db_path)
    idx_dir = cfg.resolve_path(cfg.paths.index_dir)
    doc_count = 0
    chunk_count = 0
    index_count = 0
    if db_path.exists():
        store = SQLiteStore(db_path)
        doc_count = len(store.list_documents())
        chunk_count = store.count_chunks()
    if (idx_dir / "vectors.npy").exists():
        index = VectorIndex(idx_dir)
        index_count = len(index)

    sample_dir = cfg.resolve_path(cfg.paths.sample_dir)
    corpus_dir = cfg.resolve_path(cfg.paths.corpus_dir)
    sample_files = len([p for p in sample_dir.glob("*") if p.is_file()]) if sample_dir.exists() else 0
    corpus_files = len([p for p in corpus_dir.glob("*") if p.is_file()]) if corpus_dir.exists() else 0

    try:
        frozen_ok, frozen_mismatches, frozen_live = verify_frozen_manifest(project_root)
        frozen_info = {
            "verified": frozen_ok,
            "freeze_version": frozen_live.get("freeze_version"),
            "frozen_config_sha256": frozen_live.get("frozen_config_sha256"),
            "prompt_templates_sha256": frozen_live.get("prompt_templates_sha256"),
            "mismatches": frozen_mismatches,
        }
    except Exception as exc:
        frozen_info = {"verified": False, "error": str(exc)}

    report = {
        "status": "ok" if ollama_info.get("reachable") and ollama_info.get("model_installed") else "warn",
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": cpu_brand,
        "memory_gib": mem_gib,
        "profile": cfg.profile,
        "config": cfg.safe_dict(),
        "ollama": ollama_info,
        "cloud": cloud_info,
        "frozen_pr5_config": frozen_info,
        "storage": {
            "db_path": str(db_path),
            "documents": doc_count,
            "chunks": chunk_count,
            "vector_index_entries": index_count,
            "index_synced": chunk_count == index_count,
        },
        "datasets": {
            "sample_files": sample_files,
            "corpus_files": corpus_files,
        },
    }

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    print("=== LocalStudyAgent Doctor (PR4 / v0.4) ===")
    print(f"Python     : {report['python_version']} ({report['platform']})")
    print(f"Hardware   : {cpu_brand or report['machine']} | RAM: {mem_gib} GiB")
    print(f"Profile    : {cfg.profile} | Offline-first (default cloud_enabled={cfg.cloud_model.enabled})")
    print(
        f"Agent Cap  : max_steps={cfg.agent.max_steps}, max_retries={cfg.agent.max_retries_per_step}, "
        f"max_model_calls={cfg.agent.max_model_calls}, export_dir={cfg.paths.export_dir}"
    )
    print(
        f"SupportChk : enabled={cfg.support_check.enabled} | mode={cfg.support_check.mode} "
        f"| max_claims={cfg.support_check.max_claims_per_task} "
        f"| router_v2_low_ret={cfg.router_v2.low_retrieval_score_threshold}"
    )
    print(
        f"Frozen PR5 : verified={frozen_info.get('verified')} "
        f"| version={frozen_info.get('freeze_version')} "
        f"| sha256={str(frozen_info.get('frozen_config_sha256') or '')[:16]}..."
    )
    print(f"Ollama URL : {cfg.local_model.base_url} | reachable={ollama_info.get('reachable')}")
    if ollama_info.get("reachable"):
        print(
            f"Main Model : {cfg.local_model.model_name} | installed={ollama_info.get('model_installed')} "
            f"| digest_match={ollama_info.get('digest_matches')}"
        )
        print(f"Digest     : {ollama_info.get('actual_digest')}")
    else:
        print(f"Ollama Err : {ollama_info.get('error')}")
        print(f"Hint       : {ollama_info.get('hint')}")
    print(
        f"Cloud API  : {cfg.cloud_model.provider} | model={cfg.cloud_model.model_id} "
        f"| key_configured={cloud_info['api_key_configured']} | router={cfg.cloud_model.router_version}"
    )
    print(
        f"Cloud Caps : max_calls/task={cfg.cloud_model.max_requests_per_task} (cloud_mode={cfg.cloud_model.max_cloud_mode_requests_per_task}), "
        f"task_budget=¥{cfg.cloud_model.max_budget_cny:.2f}, exp_budget=¥{cfg.cloud_model.max_experiment_budget_cny:.2f}, "
        f"price_date={cfg.cloud_model.pricing.price_date}"
    )
    if args.check_cloud:
        if cloud_info.get("probe_ok"):
            print(
                f"Cloud Probe: OK | latency={cloud_info.get('probe_latency_ms')} ms "
                f"| cost=¥{cloud_info.get('probe_cost_cny', 0.0):.6f} | model={cloud_info.get('probe_model_returned')}"
            )
        else:
            print(f"Cloud Probe: FAILED | {cloud_info.get('probe_error')}")
    print(f"Embedding  : {cfg.embedding.backend} ({cfg.embedding.model_name}, max_tokens={cfg.embedding.max_tokens})")
    print(f"Library DB : {doc_count} docs, {chunk_count} chunks, {index_count} indexed vectors")
    print(f"Data files : sample={sample_files}, corpus={corpus_files}")


if __name__ == "__main__":
    main()

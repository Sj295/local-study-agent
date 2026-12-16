"""CLI: run study task via Agent (local/hybrid/cloud) or Group A Plain RAG."""

from __future__ import annotations

import argparse
from pathlib import Path

from local_study_agent.agent.rag import PlainRAGPipeline
from local_study_agent.agent.state_machine import LocalStudyAgent
from local_study_agent.config import load_config
from local_study_agent.models.cloud import CloudOpenAIAdapter
from local_study_agent.models.ollama import OllamaAdapter
from local_study_agent.retrieval.embedder import create_embedder
from local_study_agent.retrieval.index import VectorIndex
from local_study_agent.retrieval.retriever import Retriever
from local_study_agent.schemas import TaskBudget
from local_study_agent.storage.sqlite_store import SQLiteStore


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a study task via LocalStudyAgent (local/hybrid/cloud) or Group A Plain RAG."
    )
    parser.add_argument("--query", type=str, required=True, help="Task or question in Chinese or mixed Chinese/English.")
    parser.add_argument(
        "--mode",
        choices=["agent", "rag"],
        default="agent",
        help="Execution engine: agent (state machine) or rag (Group A plain RAG).",
    )
    parser.add_argument(
        "--agent-mode",
        choices=["local", "hybrid", "cloud"],
        default="local",
        help="Agent collaboration mode: local (Group B, default offline), hybrid (Group C, Router v1/v2), cloud (Group D).",
    )
    parser.add_argument(
        "--router-version",
        choices=["v1", "v2"],
        default=None,
        help="Override hybrid router version: v1 (T1-T3) or v2 (+ check_support T4 & low-retrieval T5).",
    )
    parser.add_argument(
        "--check-support",
        action="store_true",
        help="Enable local citation-support verification (check_support) even in local/v1 mode.",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument("--model", type=str, default=None, help="Override local model name (e.g., qwen3:4b).")
    parser.add_argument("--cloud-model", type=str, default=None, help="Override cloud model ID.")
    parser.add_argument(
        "--no-cloud",
        action="store_true",
        help="Force cloud_model.enabled=False even in hybrid/cloud mode (verifies zero-network guard).",
    )
    parser.add_argument("--max-cloud-calls", type=int, default=None, help="Override per-task max cloud requests.")
    parser.add_argument("--max-budget-cny", type=float, default=None, help="Override per-task max cloud cost (CNY).")
    parser.add_argument("--doc-id", action="append", default=None, help="Restrict retrieval to specific doc_id(s).")
    parser.add_argument("--top-k", type=int, default=None, help="Override top_k.")
    parser.add_argument("--no-export", action="store_true", help="Disable Markdown file export in agent mode.")
    parser.add_argument(
        "--inject-transient-fault",
        action="store_true",
        help="Inject a 1-time transient_timeout on search_documents to verify bounded retry recovery.",
    )
    parser.add_argument(
        "--inject-local-fault",
        choices=["invalid_json", "invalid_citation", "disallowed_tool", "unsupported_claim"],
        default=None,
        help="Deterministically inject local failure to reproduce Router v1/v2 cloud escalation.",
    )
    parser.add_argument("--json", action="store_true", help="Output structured JSON.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    cfg = load_config(args.config, project_root=project_root)
    if args.top_k is not None:
        cfg.retrieval.top_k = args.top_k
        cfg.agent.default_top_k = args.top_k
    if args.cloud_model:
        cfg.cloud_model.model_id = args.cloud_model
    if args.router_version:
        cfg.cloud_model.router_version = args.router_version
        if args.router_version == "v2":
            cfg.support_check.enabled = True
    if args.check_support:
        cfg.support_check.enabled = True

    if args.no_cloud:
        cfg.cloud_model.enabled = False
    elif args.agent_mode in {"hybrid", "cloud"}:
        # User explicitly opted into hybrid/cloud on CLI
        cfg.cloud_model.enabled = True

    store = SQLiteStore(cfg.resolve_path(cfg.paths.db_path))
    embedder = create_embedder(cfg.embedding)
    index = VectorIndex(cfg.resolve_path(cfg.paths.index_dir), model_id=embedder.model_id)
    retriever = Retriever(cfg, store, index, embedder)
    local_model = OllamaAdapter(cfg.local_model, model_name_override=args.model)
    cloud_adapter = (
        CloudOpenAIAdapter(cfg.cloud_model)
        if args.agent_mode in {"hybrid", "cloud"}
        else None
    )

    try:
        if args.mode == "rag":
            rag = PlainRAGPipeline(cfg, store, retriever, local_model)
            response = rag.answer(args.query, doc_ids=args.doc_id, top_k=args.top_k)
            if args.json:
                print(response.model_dump_json(indent=2))
                return
            print(f"=== Group A Plain RAG ({response.model_id}) ===")
            print(f"Task ID : {response.task_id}")
            print(
                f"Latency : {response.latency_ms:.0f} ms | Insufficient={response.insufficient_evidence} | Truncated={response.truncated}"
            )
            print("\n--- 回答 ---")
            print(response.answer)
            if response.evidence:
                print("\n--- 可定位引用证据 ---")
                for i, ev in enumerate(response.evidence, start=1):
                    snippet = ev.quote.replace("\n", " ")[:220]
                    print(f"[{i}] {ev.chunk_id} | {ev.doc_title} | {ev.location} | score={ev.score:.3f}")
                    print(f"    原文片段：{snippet}...")
            return

        agent = LocalStudyAgent(cfg, store, retriever, local_model, cloud_model=cloud_adapter)
        fault = (
            {"tool": "search_documents", "fail_times": 1, "error_type": "transient_timeout"}
            if args.inject_transient_fault
            else None
        )
        local_fault = None
        if args.inject_local_fault:
            if args.inject_local_fault == "disallowed_tool":
                stage = "planning"
                ftimes = 2
            elif args.inject_local_fault == "unsupported_claim":
                stage = "checking_support"
                ftimes = 6
            else:
                stage = "generating"
                ftimes = 2
            local_fault = {"stage": stage, "fail_times": ftimes, "error_type": args.inject_local_fault}

        task_budget = None
        if args.max_cloud_calls is not None or args.max_budget_cny is not None:
            default_calls = (
                0
                if args.agent_mode == "local"
                else (
                    cfg.cloud_model.max_cloud_mode_requests_per_task
                    if args.agent_mode == "cloud"
                    else cfg.cloud_model.max_requests_per_task
                )
            )
            default_budget = 0.0 if args.agent_mode == "local" else cfg.cloud_model.max_budget_cny
            task_budget = TaskBudget(
                max_steps=cfg.agent.max_steps,
                max_retries_per_step=cfg.agent.max_retries_per_step,
                max_model_calls=cfg.agent.max_model_calls,
                max_cloud_calls=(
                    default_calls if args.max_cloud_calls is None else max(0, args.max_cloud_calls)
                ),
                max_cost_cny=(
                    default_budget if args.max_budget_cny is None else max(0.0, args.max_budget_cny)
                ),
            )

        resp = agent.run(
            args.query,
            doc_ids=args.doc_id,
            execution_mode=args.agent_mode,
            budget=task_budget,
            export=not args.no_export,
            fault_injection=fault,
            local_fault_injection=local_fault,
        )
    finally:
        if cfg.embedding.unload_after_embed:
            embedder.unload()

    if args.json:
        print(resp.model_dump_json(indent=2))
        return

    mode_titles = {
        "local": f"Group B Local Agent ({resp.model_id})",
        "hybrid": f"Group C Hybrid Agent [{resp.router_version}] (local={resp.model_id}, cloud={resp.cloud_model_id or cfg.cloud_model.model_id})",
        "cloud": f"Group D Cloud Agent ({resp.model_id})",
    }
    print(f"=== {mode_titles[resp.execution_mode]} ===")
    print(
        f"Task ID : {resp.task_id} | Type: {resp.task_type} | Status: {resp.status} "
        f"| CompletionSource: {resp.completion_source} | Router: {resp.router_version}"
    )
    cost_str = "UNKNOWN" if resp.cost_unknown else f"¥{resp.cost_cny:.6f}"
    print(
        f"Latency : {resp.latency_ms:.0f} ms | LocalCalls={resp.local_model_calls} (SupportCalls={resp.support_check_calls}) | "
        f"CloudCalls={resp.cloud_calls} | ToolCalls={resp.tool_calls_valid}/{resp.tool_calls} | "
        f"Retries={resp.retry_count} | Repairs={resp.repair_count} | Cost={cost_str} (price_date={resp.price_date})"
    )
    print(f"States  : {' -> '.join(resp.state_trace)}")
    if resp.support_check is not None:
        sc = resp.support_check
        print(
            f"\n--- 引用支持性校验（check_support, passed={sc.passed}, "
            f"checked={sc.checked_claims}, supported={sc.supported_count}, "
            f"unsupported={sc.unsupported_count}, uncertain={sc.uncertain_count}, "
            f"latency={resp.support_check_latency_ms:.0f} ms）---"
        )
        for idx, item in enumerate(sc.items, start=1):
            print(f"  [{idx}] [{item.verdict}] {item.chunk_ids} | {item.reason}")
            print(f"      断言：{item.claim[:120]}")
    if resp.escalations:
        print(f"\n--- 路由 {resp.router_version} 升级记录 ---")
        for e in resp.escalations:
            status_tag = "ESCALATED_OK" if (e.escalated and e.succeeded) else (
                "ESCALATED_FAIL" if e.escalated else f"DENIED:{e.denied_reason}"
            )
            print(
                f"  [{e.trigger_code} @ {e.stage}] {status_tag} | chunks={len(e.uploaded_chunk_ids)} "
                f"| chars={e.uploaded_chars} | cost=¥{e.cost_cny:.6f} | {e.reason}"
            )
    print("\n--- 执行步骤 ---")
    for s in resp.steps:
        detail = s.result_summary or s.error or ""
        print(f"  [{s.step_index}] {s.tool_name} ({s.status}): {detail}")
    print("\n--- 执行结果 ---")
    print(resp.answer)
    if resp.evidence:
        print("\n--- 可定位引用证据 ---")
        for i, ev in enumerate(resp.evidence, start=1):
            snippet = ev.quote.replace("\n", " ")[:180]
            print(f"[{i}] {ev.chunk_id} | {ev.doc_title} | {ev.location} | score={ev.score:.3f}")
            print(f"    原文片段：{snippet}...")
    if resp.export_artifact:
        print(f"\n--- 已导出 Markdown ---\n{resp.export_artifact.path} ({resp.export_artifact.size_bytes} bytes)")
    if resp.failure_reason:
        print(f"\n[失败原因] {resp.failure_reason}")


if __name__ == "__main__":
    main()

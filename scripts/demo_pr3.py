"""Reproducible PR3 demo script: offline zero-budget guard, Router v1 cloud escalation, and cloud-failure handling."""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from pathlib import Path
from typing import Any

import httpx

from local_study_agent.agent.budget import ExperimentBudgetLedger
from local_study_agent.agent.state_machine import LocalStudyAgent
from local_study_agent.config import load_config
from local_study_agent.ingest.pipeline import IngestionPipeline
from local_study_agent.models.cloud import CloudOpenAIAdapter
from local_study_agent.models.ollama import OllamaAdapter
from local_study_agent.retrieval.embedder import HashEmbedder, create_embedder
from local_study_agent.retrieval.index import VectorIndex
from local_study_agent.retrieval.retriever import Retriever
from local_study_agent.schemas import (
    AgentPlan,
    AgentPlanStep,
    EvidenceDecisionPayload,
    GroundedAnswerPayload,
    QuizGenerationPayload,
    QuizItem,
    RunEvent,
    StructuredPlan,
    TaskBudget,
    ToolSelection,
)
from local_study_agent.storage.sqlite_store import SQLiteStore
from local_study_agent.tools.executor import ToolExecutor


def _extract_first_available_cid(prompt: str, fallback: str) -> str:
    m = re.search(r"可用 chunk_id 列表：\[([^\]]+)\]", prompt)
    if m:
        first = m.group(1).split(",")[0].strip().strip("'\"")
        if first:
            return first
    return fallback


def _build_mock_cloud_transport(valid_chunk_ids: list[str], *, mode: str = "ok") -> httpx.MockTransport:
    fallback_cid = valid_chunk_ids[0] if valid_chunk_ids else "chunk_0"

    def handler(request: httpx.Request) -> httpx.Response:
        if mode == "timeout":
            raise httpx.ReadTimeout("Simulated cloud read timeout", request=request)
        if mode == "http_500":
            return httpx.Response(500, json={"error": {"message": "Simulated upstream 500 error"}})
        payload_body = json.loads(request.content.decode("utf-8"))
        user_msg = payload_body["messages"][-1]["content"]
        cid = _extract_first_available_cid(user_msg, fallback_cid)
        if "练习题" in user_msg:
            content_obj: dict[str, Any] = {
                "title": "注意力机制概念练习题（云端升级修复）",
                "items": [
                    {
                        "question_number": 1,
                        "question": "缩放点积注意力为什么要除以根号 d_k？",
                        "answer": "避免点积值过大导致 softmax 进入梯度极小的饱和区。",
                        "explanation": "缩放后保持点积方差稳定，防止梯度消失。",
                        "cited_chunk_ids": [cid],
                    },
                    {
                        "question_number": 2,
                        "question": "多头注意力机制的核心优势是什么？",
                        "answer": "并行在不同表示子空间捕获语义依赖。",
                        "explanation": "每个头独立投影并最终拼接映射，增强表达能力。",
                        "cited_chunk_ids": [cid],
                    },
                ],
                "cited_chunk_ids": [cid],
                "insufficient_evidence": False,
                "missing_info": "",
            }
        else:
            content_obj = {
                "answer": f"在缩放点积注意力中，Q 和 K 内积除以根号 d_k 可避免点积过大导致 softmax 饱和与梯度消失 [{cid}]。",
                "cited_chunk_ids": [cid],
                "insufficient_evidence": False,
                "missing_info": "",
            }
        return httpx.Response(
            200,
            json={
                "id": "mock-chatcmpl-pr3",
                "model": "deepseek-v4.1-flash-1017",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": json.dumps(content_obj, ensure_ascii=False)},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 920, "completion_tokens": 240, "total_tokens": 1160},
            },
        )

    return httpx.MockTransport(handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PR3 Router v1 & Budget Ledger demonstration.")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run fully offline using deterministic mock local/cloud responses (zero API key required).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/demo_pr3_transcript.json"),
        help="Output JSON transcript path.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    cfg = load_config("configs/default.yaml", project_root=project_root)
    cfg.cloud_model.enabled = True
    sample_dir = cfg.resolve_path(cfg.paths.sample_dir)

    exp_ledger = ExperimentBudgetLedger(
        max_cost_cny=cfg.cloud_model.max_experiment_budget_cny,
        pricing=cfg.cloud_model.pricing,
    )

    if args.mock:
        cfg.embedding.backend = "hash"
        cfg.retrieval.min_score_threshold = 0.01

    embedder = HashEmbedder() if args.mock else create_embedder(cfg.embedding)
    local_adapter: Any = None
    transcript: list[dict[str, Any]] = []

    try:
        with tempfile.TemporaryDirectory(prefix="lsa_demo_pr3_") as tmp_str:
            tmp_root = Path(tmp_str)
            store = SQLiteStore(tmp_root / "demo.db")
            index = VectorIndex(tmp_root / "index", model_id=embedder.model_id)
            IngestionPipeline(cfg, store, index, embedder).ingest_path(sample_dir)
            retriever = Retriever(cfg, store, index, embedder)
            export_dir = cfg.resolve_path(cfg.paths.export_dir)
            all_chunks = store.list_chunks()
            sample_cids = [c.chunk_id for c in all_chunks[:4]]

            if args.mock:
                from local_study_agent.models.base import ModelAdapter

                class _DemoLocalModel(ModelAdapter):
                    model_id = "mock-qwen3:8b"

                    def generate_plan(self, goal, *, available_tools, context_hint="", task_id=""):
                        return (
                            StructuredPlan(
                                goal_summary=goal,
                                steps=[{"step_index": 1, "action": "检索资料", "tool_name": available_tools[0]}],
                            ),
                            RunEvent(task_id=task_id, stage="generate_plan", model_id=self.model_id),
                        )

                    def select_tool(self, instruction, *, tools, system_prompt=None, task_id=""):
                        return (
                            ToolSelection(tool_name="search_documents", arguments={"query": "注意力", "top_k": 5}),
                            RunEvent(task_id=task_id, stage="select_tool", model_id=self.model_id),
                        )

                    def generate_result(
                        self, prompt, *, schema_model, system_prompt=None, task_id="", stage="gen", num_predict=None
                    ):
                        if schema_model is AgentPlan:
                            p = AgentPlan(
                                task_type="quiz_generation" if "练习题" in prompt else "factual_qa",
                                goal_summary="演示任务",
                                search_queries=["缩放点积注意力 根号 d_k 多头注意力"],
                                expected_count=2 if "2 道" in prompt else None,
                                steps=[
                                    AgentPlanStep(step_index=1, action="检索讲义", tool_name="search_documents"),
                                    AgentPlanStep(step_index=2, action="读取分块", tool_name="read_chunks"),
                                    AgentPlanStep(step_index=3, action="校验输出", tool_name="validate_result"),
                                    AgentPlanStep(step_index=4, action="导出结果", tool_name="export_markdown"),
                                ],
                            )
                        elif schema_model is EvidenceDecisionPayload:
                            p = EvidenceDecisionPayload(decision="generate", reason="证据充分")
                        else:
                            cid = _extract_first_available_cid(prompt, sample_cids[0])
                            p = GroundedAnswerPayload(
                                answer=f"本地模型独立回答：缩放点积注意力除以根号 d_k 可防止 softmax 梯度消失 [{cid}]。",
                                cited_chunk_ids=[cid],
                            )
                        return p, RunEvent(
                            task_id=task_id,
                            stage=stage,
                            model_id=self.model_id,
                            prompt_tokens=300,
                            completion_tokens=100,
                            done_reason="stop",
                        )

                local_adapter = _DemoLocalModel()
                cloud_ok = CloudOpenAIAdapter(
                    cfg.cloud_model,
                    api_key="mock-key-never-logged",
                    transport=_build_mock_cloud_transport(sample_cids, mode="ok"),
                )
                cloud_timeout = CloudOpenAIAdapter(
                    cfg.cloud_model,
                    api_key="mock-key-never-logged",
                    transport=_build_mock_cloud_transport(sample_cids, mode="timeout"),
                )
            else:
                local_adapter = OllamaAdapter(cfg.local_model)
                cloud_ok = CloudOpenAIAdapter(cfg.cloud_model)
                cloud_timeout = CloudOpenAIAdapter(
                    cfg.cloud_model,
                    api_key="mock-timeout-demo",
                    transport=_build_mock_cloud_transport(sample_cids, mode="timeout"),
                )

            agent = LocalStudyAgent(
                cfg,
                store,
                retriever,
                local_adapter,
                cloud_model=cloud_ok,
                tool_executor=ToolExecutor(retriever=retriever, export_dir=export_dir),
                experiment_ledger=exp_ledger,
            )

            scenarios = [
                (
                    "demo_01_local_independent",
                    "hybrid 模式本地独立完成（0 次云端调用）",
                    "在 Transformer 缩放点积注意力中，为什么要除以根号 d_k？请标明来源。",
                    None,
                    TaskBudget(max_steps=8, max_retries_per_step=1, max_model_calls=12, max_cloud_calls=2, max_cost_cny=0.50),
                    agent,
                ),
                (
                    "demo_02_t3_validation_escalation",
                    "本地校验失败（含虚假引用）→ 路由 v1 T3 升级云端 → 云端输出通过校验 → 导出 Markdown",
                    "根据注意力机制讲义编写 2 道练习题（含题干、答案、解析与来源）。",
                    {"stage": "generating", "fail_times": 2, "error_type": "invalid_citation"},
                    TaskBudget(max_steps=8, max_retries_per_step=1, max_model_calls=12, max_cloud_calls=2, max_cost_cny=0.50),
                    agent,
                ),
                (
                    "demo_03_zero_budget_block",
                    "预算为 ¥0.00 时拦截云端升级（0 次网络请求）",
                    "在 Transformer 缩放点积注意力中，为什么要除以根号 d_k？",
                    {"stage": "generating", "fail_times": 2, "error_type": "invalid_citation"},
                    TaskBudget(max_steps=8, max_retries_per_step=1, max_model_calls=12, max_cloud_calls=2, max_cost_cny=0.0),
                    agent,
                ),
                (
                    "demo_04_cloud_timeout_conservative_cost",
                    "云端超时后保守费用入账并明确终止（不无限重试）",
                    "在 Transformer 缩放点积注意力中，为什么要除以根号 d_k？",
                    {"stage": "generating", "fail_times": 2, "error_type": "invalid_json"},
                    TaskBudget(max_steps=8, max_retries_per_step=1, max_model_calls=12, max_cloud_calls=2, max_cost_cny=0.50),
                    LocalStudyAgent(
                        cfg,
                        store,
                        retriever,
                        local_adapter,
                        cloud_model=cloud_timeout,
                        tool_executor=ToolExecutor(retriever=retriever, export_dir=export_dir),
                        experiment_ledger=exp_ledger,
                    ),
                ),
            ]

            for sid, title, query, lfault, budget, run_agent in scenarios:
                print(f"\n=== {sid}: {title} ===")
                resp = run_agent.run(
                    query,
                    execution_mode="hybrid",
                    budget=budget,
                    export=True,
                    local_fault_injection=lfault,
                    persist_task=False,
                )
                print(
                    f"Status={resp.status} | Source={resp.completion_source} | "
                    f"LocalCalls={resp.local_model_calls} | CloudCalls={resp.cloud_calls} | "
                    f"Cost=¥{resp.cost_cny:.6f} | UploadedChunks={len(resp.cloud_uploaded_chunks)}"
                )
                print(f"States: {' -> '.join(resp.state_trace)}")
                if resp.escalations:
                    for e in resp.escalations:
                        print(f"  Escalation: {e.trigger_code} | escalated={e.escalated} | denied={e.denied_reason} | ok={e.succeeded}")
                if resp.export_artifact:
                    print(f"  Exported: {resp.export_artifact.filename} ({resp.export_artifact.size_bytes} bytes)")
                if resp.failure_reason:
                    print(f"  Failure: {resp.failure_reason}")
                transcript.append(
                    {
                        "scenario_id": sid,
                        "title": title,
                        "mock_mode": args.mock,
                        "status": resp.status,
                        "completion_source": resp.completion_source,
                        "state_trace": resp.state_trace,
                        "local_model_calls": resp.local_model_calls,
                        "cloud_calls": resp.cloud_calls,
                        "cost_cny": resp.cost_cny,
                        "price_date": resp.price_date,
                        "cloud_uploaded_chunks": resp.cloud_uploaded_chunks,
                        "cloud_uploaded_chars": resp.cloud_uploaded_chars,
                        "escalations": [e.model_dump() for e in resp.escalations],
                        "exported": resp.export_artifact.filename if resp.export_artifact else None,
                        "failure_reason": resp.failure_reason,
                        "latency_ms": round(resp.latency_ms, 2),
                    }
                )
    finally:
        embedder.unload()
        if isinstance(local_adapter, OllamaAdapter):
            local_adapter.unload()

    out_path = args.output if args.output.is_absolute() else (project_root / args.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "mock_mode": args.mock,
                "cloud_model": cfg.cloud_model.model_id,
                "price_date": cfg.cloud_model.pricing.price_date,
                "experiment_budget": exp_ledger.summary(),
                "scenarios": transcript,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved PR3 demo transcript to {out_path}")


if __name__ == "__main__":
    main()

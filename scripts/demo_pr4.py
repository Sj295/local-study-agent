"""Reproducible PR4 demo script: dev_23 intent fix, check_support, Router v2 (T4/T5), and zero-budget guard."""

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
    PlanDayItem,
    QueryRewritePayload,
    QuizGenerationPayload,
    QuizItem,
    RunEvent,
    StructuredPlan,
    StudyPlanPayload,
    SupportJudgePayload,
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


def _build_mock_cloud_transport(valid_chunk_ids: list[str]) -> httpx.MockTransport:
    fallback_cid = valid_chunk_ids[0] if valid_chunk_ids else "chunk_0"

    def handler(request: httpx.Request) -> httpx.Response:
        payload_body = json.loads(request.content.decode("utf-8"))
        user_msg = payload_body["messages"][-1]["content"]
        cid = _extract_first_available_cid(user_msg, fallback_cid)

        if "学习计划" in user_msg or "复习计划" in user_msg:
            content_obj: dict[str, Any] = {
                "title": "两日课程核心复习计划（云端低置信综合生成）",
                "days": [
                    {
                        "day": 1,
                        "topic": "核心概念与机制回顾",
                        "study_points": ["依据已读取课程片段梳理缩放点积注意力核心机制。"],
                        "self_check_tasks": ["复述缩放因子 1/sqrt(d_k) 的作用。"],
                        "cited_chunk_ids": [cid],
                    },
                    {
                        "day": 2,
                        "topic": "系统结构与实践梳理",
                        "study_points": ["结合讲义原文归纳多头注意力与编码器流程。"],
                        "self_check_tasks": ["结合讲义内容完成自测复盘。"],
                        "cited_chunk_ids": [cid],
                    },
                ],
                "cited_chunk_ids": [cid],
                "insufficient_evidence": False,
                "missing_info": "",
            }
        elif "练习题" in user_msg:
            content_obj = {
                "title": "注意力机制概念练习题（云端 T4 支持性修复）",
                "items": [
                    {
                        "question_number": 1,
                        "question": "缩放点积注意力为什么要除以根号 d_k？",
                        "answer": "防止点积过大导致 softmax 进入梯度极小的饱和区。",
                        "explanation": "严格依据讲义原文：除以根号 d_k 可稳定数值尺度并缓解梯度消失。",
                        "cited_chunk_ids": [cid],
                    },
                    {
                        "question_number": 2,
                        "question": "多头注意力机制有什么作用？",
                        "answer": "并行在不同表示子空间捕获语义关联。",
                        "explanation": "严格依据讲义原文：多头并行投影并拼接映射以增强表达。",
                        "cited_chunk_ids": [cid],
                    },
                ],
                "cited_chunk_ids": [cid],
                "insufficient_evidence": False,
                "missing_info": "",
            }
        else:
            content_obj = {
                "answer": f"严格依据课程讲义原文：缩放点积注意力除以根号 d_k 可防止 softmax 梯度消失 [{cid}]。",
                "cited_chunk_ids": [cid],
                "insufficient_evidence": False,
                "missing_info": "",
            }

        return httpx.Response(
            200,
            json={
                "id": "mock-chatcmpl-pr4",
                "model": "deepseek-v4.1-flash-1017",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": json.dumps(content_obj, ensure_ascii=False)},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 980, "completion_tokens": 260, "total_tokens": 1240},
            },
        )

    return httpx.MockTransport(handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PR4 check_support & Router v2 (T4/T5) demonstration.")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run fully offline using deterministic mock local/cloud responses (zero API key required).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/demo_pr4_transcript.json"),
        help="Output JSON transcript path.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    cfg = load_config("configs/default.yaml", project_root=project_root)
    cfg.cloud_model.enabled = True
    cfg.cloud_model.router_version = "v2"
    cfg.support_check.enabled = True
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
        with tempfile.TemporaryDirectory(prefix="lsa_demo_pr4_") as tmp_str:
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

                class _DemoLocalPR4Model(ModelAdapter):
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
                        cid = _extract_first_available_cid(prompt, sample_cids[0])
                        if schema_model is AgentPlan:
                            first_line = prompt.splitlines()[0] if prompt else ""
                            if "学习计划" in first_line or "复习计划" in first_line:
                                ttype = "constrained_plan"
                                edays = 2
                                ecnt = None
                            elif "练习题" in first_line:
                                ttype = "quiz_generation"
                                edays = None
                                ecnt = 2
                            else:
                                ttype = "factual_qa"
                                edays = None
                                ecnt = None
                            p: Any = AgentPlan(
                                task_type=ttype,
                                goal_summary="PR4 演示任务",
                                search_queries=["缩放点积注意力 智能体范式 RAG"],
                                expected_count=ecnt,
                                expected_days=edays,
                                steps=[
                                    AgentPlanStep(step_index=1, action="检索讲义", tool_name="search_documents"),
                                    AgentPlanStep(step_index=2, action="读取分块", tool_name="read_chunks"),
                                    AgentPlanStep(step_index=3, action="结构校验", tool_name="validate_result"),
                                    AgentPlanStep(step_index=4, action="支持性校验", tool_name="check_support"),
                                    AgentPlanStep(step_index=5, action="导出结果", tool_name="export_markdown"),
                                ],
                            )
                        elif schema_model is EvidenceDecisionPayload:
                            p = EvidenceDecisionPayload(decision="generate", reason="证据充分")
                        elif schema_model is QueryRewritePayload:
                            p = QueryRewritePayload(
                                rewritten_query="Transformer 缩放点积注意力 自注意力 复习重点",
                                reason="改写检索核心术语",
                            )
                        elif schema_model is SupportJudgePayload:
                            p = SupportJudgePayload(
                                verdict="supported",
                                reason="断言与引用原文直接一致",
                                evidence_quote="除以根号 d_k",
                            )
                        elif schema_model is StudyPlanPayload:
                            p = StudyPlanPayload(
                                title="2 天智能体与注意力复习计划（本地修复后意图分类）",
                                days=[
                                    PlanDayItem(
                                        day=1,
                                        topic="智能体基础与核心概念",
                                        study_points=["梳理讲义中的智能体交互闭环与基础范式。"],
                                        self_check_tasks=["自测题方向：复述 ReAct 思考与行动循环。"],
                                        cited_chunk_ids=[cid],
                                    ),
                                    PlanDayItem(
                                        day=2,
                                        topic="检索增强与实践复习",
                                        study_points=["回顾讲义中的分块检索与引用溯源要点。"],
                                        self_check_tasks=["自测题方向：说明引用有效与引用支持的区别。"],
                                        cited_chunk_ids=[cid],
                                    ),
                                ],
                                cited_chunk_ids=[cid],
                            )
                        elif schema_model is QuizGenerationPayload:
                            p = QuizGenerationPayload(
                                title="注意力机制概念练习题",
                                items=[
                                    QuizItem(
                                        question_number=1,
                                        question="缩放点积注意力为什么要除以根号 d_k？",
                                        answer="防止点积过大导致 softmax 饱和。",
                                        explanation="缩放因子保持梯度稳定。",
                                        cited_chunk_ids=[cid],
                                    ),
                                    QuizItem(
                                        question_number=2,
                                        question="多头注意力的作用是什么？",
                                        answer="在多个子空间并行关注不同语义关系。",
                                        explanation="提升表示能力。",
                                        cited_chunk_ids=[cid],
                                    ),
                                ],
                                cited_chunk_ids=[cid],
                            )
                        else:
                            p = GroundedAnswerPayload(
                                answer=f"缩放点积注意力通过除以根号 d_k 缓解 softmax 梯度消失 [{cid}]。",
                                cited_chunk_ids=[cid],
                            )
                        return p, RunEvent(
                            task_id=task_id,
                            stage=stage,
                            model_id=self.model_id,
                            prompt_tokens=320,
                            completion_tokens=110,
                            done_reason="stop",
                        )

                local_adapter = _DemoLocalPR4Model()
                cloud_ok = CloudOpenAIAdapter(
                    cfg.cloud_model,
                    api_key="mock-key-never-logged",
                    transport=_build_mock_cloud_transport(sample_cids),
                )
            else:
                local_adapter = OllamaAdapter(cfg.local_model)
                cloud_ok = CloudOpenAIAdapter(cfg.cloud_model)

            cfg_default_v2 = cfg.model_copy(deep=True)
            if args.mock:
                cfg_default_v2.router_v2.low_retrieval_score_threshold = 0.01

            cfg_high_low_ret = cfg.model_copy(deep=True)
            cfg_high_low_ret.router_v2.low_retrieval_score_threshold = 0.99 if args.mock else 0.85

            agent_v2 = LocalStudyAgent(
                cfg_default_v2,
                store,
                retriever,
                local_adapter,
                cloud_model=cloud_ok,
                tool_executor=ToolExecutor(retriever=retriever, export_dir=export_dir),
                experiment_ledger=exp_ledger,
            )
            agent_t5 = LocalStudyAgent(
                cfg_high_low_ret,
                store,
                retriever,
                local_adapter,
                cloud_model=cloud_ok,
                tool_executor=ToolExecutor(retriever=retriever, export_dir=export_dir),
                experiment_ledger=exp_ledger,
            )

            scenarios = [
                (
                    "demo_pr4_01_dev23_intent_fix",
                    "dev_23 意图优先级修复：含“自测题方向”的 2 天学习计划正确识别为 constrained_plan 并本地通过 check_support",
                    "请基于讲义为智能体主题制定一份 2 天学习计划，第 1 天学基础概念，第 2 天学检索与实践，每天写明复习目标和自测题方向，并标注来源。",
                    None,
                    TaskBudget(max_steps=8, max_retries_per_step=1, max_model_calls=12, max_cloud_calls=2, max_cost_cny=0.50),
                    agent_v2,
                ),
                (
                    "demo_pr4_02_v2_t4_unsupported_to_cloud",
                    "check_support 检出不支持断言（修复后仍不支持）→ 路由 v2 T4 升级云端 → 云端输出再过 validate_result 与 check_support",
                    "根据注意力机制讲义编写 2 道练习题（含题干、答案、解析与来源）。",
                    {"stage": "checking_support", "fail_times": 6, "error_type": "unsupported_claim"},
                    TaskBudget(max_steps=8, max_retries_per_step=1, max_model_calls=12, max_cloud_calls=2, max_cost_cny=0.50),
                    agent_v2,
                ),
                (
                    "demo_pr4_03_v2_t5_low_retrieval_to_cloud",
                    "综合任务检索置信度低且改写检索后仍低于阈值 → 路由 v2 T5 升级云端完成综合生成与校验",
                    "请结合讲义制定一份 2 天注意力机制复习计划，每天含学习要点与自测任务，并标注来源。",
                    None,
                    TaskBudget(max_steps=8, max_retries_per_step=1, max_model_calls=12, max_cloud_calls=2, max_cost_cny=0.50),
                    agent_t5,
                ),
                (
                    "demo_pr4_04_zero_budget_blocks_v2_t4",
                    "预算为 ¥0.00 时拦截路由 v2 T4 升级（0 次网络请求，如实保留 support_check.passed=False）",
                    "在 Transformer 缩放点积注意力中，为什么要除以根号 d_k？请标明来源。",
                    {"stage": "checking_support", "fail_times": 6, "error_type": "unsupported_claim"},
                    TaskBudget(max_steps=8, max_retries_per_step=1, max_model_calls=12, max_cloud_calls=2, max_cost_cny=0.0),
                    agent_v2,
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
                sc_pass = resp.support_check.passed if resp.support_check else None
                print(
                    f"Type={resp.task_type} | Status={resp.status} | Source={resp.completion_source} | Router={resp.router_version} | "
                    f"SupportPass={sc_pass} (calls={resp.support_check_calls}) | LowRet={resp.low_retrieval_triggered} | "
                    f"LocalCalls={resp.local_model_calls} | CloudCalls={resp.cloud_calls} | Cost=¥{resp.cost_cny:.6f}"
                )
                print(f"States: {' -> '.join(resp.state_trace)}")
                if resp.escalations:
                    for e in resp.escalations:
                        print(f"  Escalation: {e.trigger_code} | escalated={e.escalated} | denied={e.denied_reason} | ok={e.succeeded}")
                if resp.export_artifact:
                    print(f"  Exported: {resp.export_artifact.filename} ({resp.export_artifact.size_bytes} bytes)")
                transcript.append(
                    {
                        "scenario_id": sid,
                        "title": title,
                        "mock_mode": args.mock,
                        "task_type": resp.task_type,
                        "router_version": resp.router_version,
                        "status": resp.status,
                        "completion_source": resp.completion_source,
                        "state_trace": resp.state_trace,
                        "support_check_passed": sc_pass,
                        "support_check_calls": resp.support_check_calls,
                        "support_check_latency_ms": round(resp.support_check_latency_ms, 2),
                        "low_retrieval_triggered": resp.low_retrieval_triggered,
                        "local_model_calls": resp.local_model_calls,
                        "cloud_calls": resp.cloud_calls,
                        "cost_cny": resp.cost_cny,
                        "price_date": resp.price_date,
                        "cloud_uploaded_chunks": resp.cloud_uploaded_chunks,
                        "cloud_uploaded_chars": resp.cloud_uploaded_chars,
                        "escalations": [e.model_dump() for e in resp.escalations],
                        "exported": resp.export_artifact.filename if resp.export_artifact else None,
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
    print(f"\nSaved PR4 demo transcript to {out_path}")


if __name__ == "__main__":
    main()

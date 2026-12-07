"""CLI: run dev-set retrieval sweep, Group A (Plain RAG), Group B (Local Agent), A/B comparison, and fault-recovery."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from local_study_agent.evaluation.agent_eval import (
    build_ab_comparison,
    run_fault_recovery_verification,
    run_group_b_evaluation,
)
from local_study_agent.evaluation.rag_eval import run_dev_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run LocalStudyAgent dev evaluation (Group A RAG, Group B Agent, A/B comparison, fault recovery)."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/eval.yaml"), help="Evaluation YAML config.")
    parser.add_argument(
        "--group",
        choices=["a", "b", "ab", "compare-only", "fault"],
        default="b",
        help="Which evaluation target to run: a (Group A + sweep), b (Group B + A/B compare if Group A exists), ab (both), compare-only (recompute A/B JSON), fault (5 fault-recovery cases).",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Only run retrieval parameter sweep without Ollama generation (applies to group a).",
    )
    parser.add_argument(
        "--max-tasks",
        type=int,
        default=None,
        help="Optional cap on number of tasks for smoke testing.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    eval_cfg_path = args.config if args.config.is_absolute() else (project_root / args.config).resolve()
    eval_cfg = yaml.safe_load(eval_cfg_path.read_text(encoding="utf-8"))

    bench_path = (project_root / eval_cfg.get("dev_benchmark_path", "benchmarks/dev_tasks_30.json")).resolve()
    ga_path = (project_root / eval_cfg.get("output_path", "reports/eval_dev_group_a.json")).resolve()
    gb_path = (
        project_root / eval_cfg.get("group_b", {}).get("output_path", "reports/eval_dev_group_b.json")
    ).resolve()
    ab_path = (project_root / eval_cfg.get("ab_comparison_path", "reports/eval_dev_ab_comparison.json")).resolve()
    fault_path = (
        project_root / eval_cfg.get("fault_recovery_path", "reports/fault_recovery_verification.json")
    ).resolve()

    if args.group in {"a", "ab"} or args.retrieval_only:
        report_a = run_dev_evaluation(
            eval_cfg_path,
            project_root=project_root,
            skip_generation=args.retrieval_only,
        )
        ga = report_a.get("group_a_summary") or {}
        if ga:
            print(
                f"\nGroup A Summary ({ga.get('model')}): "
                f"DocRecall@{ga.get('top_k')}={ga.get('doc_recall_at_k_mean')}, "
                f"CiteValid={ga.get('citation_validity_rate')}, "
                f"RefusalAcc={ga.get('refusal_accuracy')}, "
                f"ProgPass={ga.get('program_check_passed_count')}/{ga.get('total_tasks')}"
            )
        if args.retrieval_only:
            return

    if args.group in {"b", "ab"}:
        report_b = run_group_b_evaluation(
            eval_cfg_path,
            project_root=project_root,
            output_path=gb_path,
            max_tasks_override=args.max_tasks,
        )
        gb = report_b.get("group_b_summary") or {}
        print(
            f"\nGroup B Summary ({gb.get('model')}): "
            f"DocRecallAll={gb.get('doc_recall_all_mean')}, "
            f"CiteValid={gb.get('citation_validity_rate')}, "
            f"ToolAcc={gb.get('tool_call_accuracy')}, "
            f"BasicPass={gb.get('program_check_passed_count')}/{gb.get('total_tasks')}, "
            f"StrictPass={gb.get('strict_check_passed_count')}/{gb.get('total_tasks')}, "
            f"Repairs={gb.get('repair_count_total')}, "
            f"MedianLat={gb.get('latency', {}).get('median_ms')}ms"
        )

    if args.group in {"b", "ab", "compare-only"} and ga_path.exists() and gb_path.exists():
        comp = build_ab_comparison(
            bench_path=bench_path,
            group_a_path=ga_path,
            group_b_path=gb_path,
            output_path=ab_path,
        )
        print(
            f"\nA/B Comparison ({comp['compared_tasks']} tasks): "
            f"A Strict={comp['group_a']['strict_constraint_passed']}/{comp['compared_tasks']} "
            f"vs B Strict={comp['group_b']['strict_constraint_passed']}/{comp['compared_tasks']} "
            f"(saved to {ab_path})"
        )

    if args.group == "fault":
        fault_report = run_fault_recovery_verification(
            project_root=project_root,
            output_path=fault_path,
            config_path=eval_cfg.get("base_config", "configs/default.yaml"),
        )
        print(
            f"\nFault-Recovery Verification: {fault_report['passed_cases']}/{fault_report['total_cases']} passed "
            f"(saved to {fault_path})"
        )


if __name__ == "__main__":
    main()

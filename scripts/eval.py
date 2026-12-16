"""CLI: run dev-set evaluations for Group A/B/C/D, PR3 escalation, and PR4 support checker / Router v1 vs v2."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from local_study_agent.evaluation.agent_eval import (
    build_ab_comparison,
    build_abcd_comparison,
    run_escalation_verification,
    run_fault_recovery_verification,
    run_group_b_evaluation,
    run_group_c_evaluation,
    run_group_d_evaluation,
)
from local_study_agent.evaluation.pr4_eval import (
    build_pr4_v1_v2_comparison,
    run_pr4_dev_comparison,
    run_router_v2_verification,
    run_support_checker_benchmark,
)
from local_study_agent.evaluation.rag_eval import run_dev_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run LocalStudyAgent dev evaluation (Group A/B/C/D, comparisons, fault recovery, PR3 escalation)."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/eval.yaml"), help="Evaluation YAML config.")
    parser.add_argument(
        "--group",
        choices=[
            "a",
            "b",
            "c",
            "d",
            "ab",
            "cd",
            "compare-only",
            "abcd-compare",
            "fault",
            "escalation",
            "support-eval",
            "router-v2-verify",
            "pr4-b",
            "pr4-cv1",
            "pr4-cv2",
            "pr4-all",
            "pr4-compare-only",
        ],
        default="b",
        help="Evaluation target to run.",
    )
    parser.add_argument(
        "--support-mode",
        choices=["single", "batch"],
        default="single",
        help="Checker mode for support-eval (single or batch).",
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
    gc_path = (
        project_root / eval_cfg.get("group_c", {}).get("output_path", "reports/eval_dev_group_c.json")
    ).resolve()
    gd_path = (
        project_root / eval_cfg.get("group_d", {}).get("output_path", "reports/eval_dev_group_d.json")
    ).resolve()
    ab_path = (project_root / eval_cfg.get("ab_comparison_path", "reports/eval_dev_ab_comparison.json")).resolve()
    abcd_path = (
        project_root / eval_cfg.get("abcd_comparison_path", "reports/eval_dev_abcd_comparison.json")
    ).resolve()
    fault_path = (
        project_root / eval_cfg.get("fault_recovery_path", "reports/fault_recovery_verification.json")
    ).resolve()
    esc_path = (
        project_root
        / eval_cfg.get("escalation_verification_path", "reports/pr3_escalation_verification.json")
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

    if args.group in {"c", "cd"}:
        report_c = run_group_c_evaluation(
            eval_cfg_path,
            project_root=project_root,
            output_path=gc_path,
            max_tasks_override=args.max_tasks,
        )
        gc = report_c.get("group_c_summary") or {}
        print(
            f"\nGroup C Summary (local={gc.get('model')}, cloud={gc.get('cloud_model')}): "
            f"StrictPass={gc.get('strict_check_passed_count')}/{gc.get('total_tasks')}, "
            f"LocalIndep={gc.get('local_independent_completion_rate')}, "
            f"CloudEscRate={gc.get('cloud_escalation_rate')}, "
            f"CloudCalls={gc.get('cloud_calls_total')}, "
            f"Cost=¥{gc.get('cost_cny_total', 0.0):.6f}, "
            f"MedianLat={gc.get('latency', {}).get('median_ms')}ms"
        )

    if args.group in {"d", "cd"}:
        report_d = run_group_d_evaluation(
            eval_cfg_path,
            project_root=project_root,
            output_path=gd_path,
            max_tasks_override=args.max_tasks,
        )
        gd = report_d.get("group_d_summary") or {}
        print(
            f"\nGroup D Summary (cloud={gd.get('cloud_model')}): "
            f"StrictPass={gd.get('strict_check_passed_count')}/{gd.get('total_tasks')}, "
            f"CiteValid={gd.get('citation_validity_rate')}, "
            f"CloudCalls={gd.get('cloud_calls_total')}, "
            f"Cost=¥{gd.get('cost_cny_total', 0.0):.6f}, "
            f"MedianLat={gd.get('latency', {}).get('median_ms')}ms"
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

    if args.group in {"c", "d", "cd", "abcd-compare"} and all(
        p.exists() for p in (ga_path, gb_path, gc_path, gd_path)
    ):
        subset_ids = eval_cfg.get("dev_subset_12_ids")
        comp4 = build_abcd_comparison(
            bench_path=bench_path,
            group_a_path=ga_path,
            group_b_path=gb_path,
            group_c_path=gc_path,
            group_d_path=gd_path,
            output_path=abcd_path,
            task_ids=subset_ids,
        )
        n = comp4["compared_tasks"]
        print(
            f"\nA/B/C/D Comparison ({n} tasks): "
            f"A={comp4['group_a']['strict_constraint_passed']}/{n} | "
            f"B={comp4['group_b']['strict_constraint_passed']}/{n} | "
            f"C={comp4['group_c']['strict_constraint_passed']}/{n} (¥{comp4['group_c']['cost_cny_total']:.6f}) | "
            f"D={comp4['group_d']['strict_constraint_passed']}/{n} (¥{comp4['group_d']['cost_cny_total']:.6f}) "
            f"(saved to {abcd_path})"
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

    if args.group == "escalation":
        esc_report = run_escalation_verification(
            project_root=project_root,
            output_path=esc_path,
            config_path=eval_cfg.get("base_config", "configs/default.yaml"),
        )
        print(
            f"\nPR3 Escalation Verification: {esc_report['passed_cases']}/{esc_report['total_cases']} passed "
            f"(cost=¥{esc_report['total_cost_cny']:.6f}, saved to {esc_path})"
        )

    if args.group == "support-eval":
        sup_bench = (
            project_root / eval_cfg.get("support_benchmark_path", "benchmarks/support_eval_dev_100.json")
        ).resolve()
        sup_out = (
            project_root
            / (
                eval_cfg.get("support_eval_path", "reports/pr4_support_checker_eval.json")
                if args.support_mode == "single"
                else "reports/pr4_support_checker_eval_batch.json"
            )
        ).resolve()
        res = run_support_checker_benchmark(
            bench_path=sup_bench,
            output_path=sup_out,
            project_root=project_root,
            config_path=eval_cfg.get("base_config", "configs/default.yaml"),
            mode=args.support_mode,
            max_pairs=args.max_tasks,
        )
        m = res["metrics"]
        print(
            f"\nPR4 Support Checker Eval ({args.support_mode}, n={m['total_pairs']}): "
            f"Unsupported P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} | "
            f"3-class Acc={m['exact_3class_accuracy']:.4f} | "
            f"SupFalseAlarm={m['supported_false_alarm_rate']:.4f} | "
            f"MedianLat={res['latency_per_pair']['median_ms']}ms (saved to {sup_out})"
        )

    if args.group == "router-v2-verify":
        rv2_out = (
            project_root
            / eval_cfg.get("router_v2_verification_path", "reports/pr4_router_v2_verification.json")
        ).resolve()
        rv2_rep = run_router_v2_verification(
            project_root=project_root,
            output_path=rv2_out,
            config_path=eval_cfg.get("base_config", "configs/default.yaml"),
        )
        print(
            f"\nPR4 Router v2 Verification: {rv2_rep['passed_cases']}/{rv2_rep['total_cases']} passed "
            f"(cost=¥{rv2_rep['total_cost_cny']:.6f}, saved to {rv2_out})"
        )

    if args.group in {"pr4-b", "pr4-cv1", "pr4-cv2", "pr4-all"}:
        gmap = {
            "pr4-b": ("b",),
            "pr4-cv1": ("c_v1",),
            "pr4-cv2": ("c_v2",),
            "pr4-all": ("b", "c_v1", "c_v2"),
        }
        comp = run_pr4_dev_comparison(
            eval_cfg_path,
            project_root=project_root,
            groups=gmap[args.group],
            max_tasks_override=args.max_tasks,
        )
        if "group_c_v2" in comp:
            n = comp["compared_tasks"]
            gb = comp["group_b"]
            g1 = comp["group_c_v1"]
            g2 = comp["group_c_v2"]
            print(
                f"\nPR4 Dev30 Comparison ({n} tasks): "
                f"B={gb['strict_constraint_passed']}/{n} | "
                f"C-v1={g1['strict_constraint_passed']}/{n} (cloud={g1['cloud_calls_total']}, ¥{g1['cost_cny_total']:.6f}) | "
                f"C-v2={g2['strict_constraint_passed']}/{n} (cloud={g2['cloud_calls_total']}, ¥{g2['cost_cny_total']:.6f})"
            )

    if args.group == "pr4-compare-only":
        pr4_cfg = eval_cfg.get("pr4_dev_comparison", {})
        comp = build_pr4_v1_v2_comparison(
            bench_path=bench_path,
            group_b_path=(project_root / pr4_cfg.get("output_group_b", "reports/eval_dev_pr4_group_b.json")).resolve(),
            group_c_v1_path=(project_root / pr4_cfg.get("output_group_c_v1", "reports/eval_dev_pr4_group_c_v1.json")).resolve(),
            group_c_v2_path=(project_root / pr4_cfg.get("output_group_c_v2", "reports/eval_dev_pr4_group_c_v2.json")).resolve(),
            output_path=(project_root / pr4_cfg.get("output_comparison", "reports/eval_dev_pr4_v1_v2_comparison.json")).resolve(),
        )
        n = comp["compared_tasks"]
        print(
            f"\nPR4 Recomputed Comparison ({n} tasks): "
            f"B={comp['group_b']['strict_constraint_passed']}/{n} | "
            f"C-v1={comp['group_c_v1']['strict_constraint_passed']}/{n} | "
            f"C-v2={comp['group_c_v2']['strict_constraint_passed']}/{n}"
        )


if __name__ == "__main__":
    main()

"""CLI: run PR5 frozen 60-task evaluations, ablations, repeatability checks, blind grading, and charts."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from local_study_agent.evaluation.blind_grading import (
    export_blind_grading_package,
    load_corpus_chunk_lookup,
    unblind_and_summarize_grades,
    write_blind_draft_review_markdown,
)
from local_study_agent.evaluation.pr5_charts import generate_pr5_charts
from local_study_agent.evaluation.pr5_eval import (
    ABLATION_GROUP_IDS,
    ALL_PR5_GROUP_IDS,
    MAIN_GROUP_IDS,
    REPEAT_GROUP_IDS,
    build_frozen_app_config,
    build_pr5_full_summary,
    run_pr5_group,
    run_pr5_posthoc_support_audit,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="PR5 Frozen 60-Task Evaluation & Ablation Runner.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/eval_pr5.yaml"),
        help="PR5 evaluation orchestration YAML.",
    )
    parser.add_argument(
        "--run",
        choices=list(ALL_PR5_GROUP_IDS) + ["main-all", "ablations-all", "repeats-all"],
        default=None,
        help="Experiment group or bundle to execute.",
    )
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoints and run from scratch.")
    parser.add_argument("--max-tasks", type=int, default=None, help="Optional cap on tasks for smoke tests.")
    parser.add_argument("--posthoc-support", action="store_true", help="Run uniform post-hoc check_support on main logs.")
    parser.add_argument("--export-blind", action="store_true", help="Export 300-sample anonymized blind grading package.")
    parser.add_argument("--render-blind-draft", action="store_true", help="Render blind Markdown review draft (before unblinding).")
    parser.add_argument("--unblind", action="store_true", help="Validate and unblind completed human grades.")
    parser.add_argument("--recompute", action="store_true", help="Recompute PR5 full summary strictly from saved JSON logs.")
    parser.add_argument("--charts", action="store_true", help="Generate all PR5 PNG charts from recomputed summary.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    cfg_path = args.config if args.config.is_absolute() else (project_root / args.config).resolve()
    eval_pr5_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    frozen_spec = yaml.safe_load(
        (project_root / eval_pr5_cfg.get("frozen_config_path", "configs/frozen_pr5.yaml")).read_text(encoding="utf-8")
    )
    outputs = eval_pr5_cfg["outputs"]

    if args.run:
        if args.run == "main-all":
            targets = MAIN_GROUP_IDS
        elif args.run == "ablations-all":
            targets = ABLATION_GROUP_IDS
        elif args.run == "repeats-all":
            targets = REPEAT_GROUP_IDS
        else:
            targets = (args.run,)

        for gid in targets:
            payload = run_pr5_group(
                cfg_path,
                project_root=project_root,
                group_id=gid,
                resume=not args.no_resume,
                max_tasks_override=args.max_tasks,
            )
            s = payload["summary"]
            print(
                f"\n[PR5 DONE:{gid}] tasks={payload['completed_tasks']}/{payload['expected_tasks']} | "
                f"Strict={s['strict_check_passed_count']}/{s['total_tasks']} "
                f"({s['strict_check_passed_rate']*100:.1f}%) | "
                f"CiteValid={s['citation_validity_rate']*100:.1f}% | "
                f"Cloud={s.get('cloud_calls_total', 0)} (¥{s.get('cost_cny_total', 0.0):.6f}) | "
                f"MedLat={s['latency']['median_ms']:.0f}ms | P95={s['latency']['p95_ms']:.0f}ms",
                flush=True,
            )

    if args.posthoc_support:
        res = run_pr5_posthoc_support_audit(
            cfg_path,
            project_root=project_root,
            resume=not args.no_resume,
        )
        for gid, ph in res.items():
            print(
                f"[PR5 Posthoc:{gid}] audited={ph['tasks_audited']} claims={ph['claims_checked']} "
                f"sup={ph['supported_claims']} unsup={ph['unsupported_claims']} "
                f"clean_rate={ph['checker_clean_task_rate']}",
                flush=True,
            )

    if args.export_blind:
        app_cfg = build_frozen_app_config(project_root, frozen_spec)
        corpus_dir = (project_root / frozen_spec["datasets"]["corpus_dir"]).resolve()
        lookup = load_corpus_chunk_lookup(app_cfg, corpus_dir)
        bg_cfg = eval_pr5_cfg.get("blind_grading", {})
        main_gids = list(bg_cfg.get("main_groups", MAIN_GROUP_IDS))
        gpaths = {g: (project_root / outputs[g]).resolve() for g in main_gids}
        pack, _key = export_blind_grading_package(
            bench_path=(project_root / frozen_spec["datasets"]["test_benchmark_path"]).resolve(),
            group_result_paths=gpaths,
            corpus_chunk_lookup=lookup,
            blind_pack_path=(project_root / outputs["blind_pack"]).resolve(),
            blind_key_path=(project_root / outputs["blind_key"]).resolve(),
            shuffle_seed=int(bg_cfg.get("shuffle_seed", 20261216)),
        )
        print(
            f"[PR5 BlindExport] Exported {pack['total_items']} anonymized items to {outputs['blind_pack']} "
            f"(secret key at {outputs['blind_key']})."
        )

    if args.render_blind_draft:
        draft_path = (project_root / "reports" / "PR5_BLIND_DRAFT_FOR_USER_REVIEW.md").resolve()
        write_blind_draft_review_markdown(
            blind_pack_path=(project_root / outputs["blind_pack"]).resolve(),
            blind_grades_path=(project_root / outputs["blind_grades"]).resolve(),
            out_path=draft_path,
        )
        print(f"[PR5 BlindDraft] Rendered strictly blinded draft review sheet to {draft_path}")

    if args.unblind:
        ub = unblind_and_summarize_grades(
            blind_pack_path=(project_root / outputs["blind_pack"]).resolve(),
            blind_key_path=(project_root / outputs["blind_key"]).resolve(),
            blind_grades_path=(project_root / outputs["blind_grades"]).resolve(),
            unblinded_output_path=(project_root / outputs["blind_unblinded"]).resolve(),
            review_md_path=(project_root / outputs["blind_review_md"]).resolve(),
        )
        print(f"[PR5 Unblind] Validated and unblinded {ub['total_graded_items']} grades -> {outputs['blind_unblinded']}")
        for gid, gs in ub["group_summaries"].items():
            print(
                f"  - {gs['display_name']}: E2E={gs['human_end_to_end_success_count']}/{gs['total_tasks']} "
                f"({gs['human_end_to_end_success_rate']*100:.1f}%) | "
                f"HumanCiteSupport={gs['claims_supported_total']}/{gs['claims_reviewed_total']} "
                f"({gs['human_citation_support_rate']*100:.1f}%)"
            )

    if args.recompute or args.unblind:
        summary = build_pr5_full_summary(cfg_path, project_root=project_root)
        print(
            f"[PR5 Summary] Recomputed summary -> {outputs['summary']} "
            f"(total PR5 cloud calls={summary['total_pr5_cloud_calls_all_runs']}, "
            f"cost=¥{summary['total_pr5_cost_cny_all_runs']:.6f})"
        )

    if args.charts:
        summary_path = (project_root / outputs["summary"]).resolve()
        if not summary_path.exists():
            build_pr5_full_summary(cfg_path, project_root=project_root)
        charts = generate_pr5_charts(summary_path, (project_root / eval_pr5_cfg.get("charts_dir", "reports/charts")).resolve())
        for ch in charts:
            print(f"[PR5 Chart] Generated {ch}")


if __name__ == "__main__":
    main()

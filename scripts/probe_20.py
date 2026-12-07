"""CLI: run the 20-task local model baseline probe."""

from __future__ import annotations

import argparse
from pathlib import Path

from local_study_agent.config import load_config
from local_study_agent.evaluation.model_probe import run_model_probe_20


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 20-task local model baseline probe.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument("--model", type=str, default=None, help="Model name (e.g. qwen3:8b or qwen3:4b).")
    parser.add_argument("--suite", type=Path, default=Path("benchmarks/model_probe_20.json"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    cfg = load_config(args.config, project_root=project_root)
    model_name = args.model or cfg.local_model.model_name
    suite_path = args.suite if args.suite.is_absolute() else (project_root / args.suite).resolve()
    if args.output is not None:
        out_path = args.output if args.output.is_absolute() else (project_root / args.output).resolve()
    else:
        safe_model = model_name.replace(":", "_")
        out_path = project_root / "reports" / f"probe_20_{safe_model}.json"

    report = run_model_probe_20(
        cfg,
        suite_path=suite_path,
        output_path=out_path,
        model_name=model_name,
    )
    s = report["summary"]
    print(
        f"\nCompleted 20-task probe for {report['model']}: "
        f"schema_valid={s['schema_valid_count']}/{s['total_tasks']}, "
        f"program_passed={s['program_check_passed_count']}/{s['total_tasks']}, "
        f"hot_median={s['hot_latency']['median_ms']}ms, "
        f"tps={s['median_tokens_per_second']}, "
        f"saved={out_path}"
    )


if __name__ == "__main__":
    main()

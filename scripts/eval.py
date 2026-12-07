"""CLI: run PR1 retrieval sweep and Group A Plain RAG dev evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

from local_study_agent.evaluation.rag_eval import run_dev_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run dev-set retrieval sweep and Group A RAG evaluation.")
    parser.add_argument("--config", type=Path, default=Path("configs/eval.yaml"), help="Evaluation YAML config.")
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Only run retrieval parameter sweep without Ollama generation.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    eval_cfg = args.config if args.config.is_absolute() else (project_root / args.config).resolve()
    report = run_dev_evaluation(
        eval_cfg,
        project_root=project_root,
        skip_generation=args.retrieval_only,
    )
    ga = report.get("group_a_summary") or {}
    if ga:
        print(
            f"\nGroup A Summary ({ga.get('model')}): "
            f"DocRecall@{ga.get('top_k')}={ga.get('doc_recall_at_k_mean')}, "
            f"CiteValid={ga.get('citation_validity_rate')}, "
            f"RefusalAcc={ga.get('refusal_accuracy')}, "
            f"ProgPass={ga.get('program_check_passed_count')}/{ga.get('total_tasks')}"
        )


if __name__ == "__main__":
    main()

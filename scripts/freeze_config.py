"""CLI to write or verify the frozen PR5 experiment configuration manifest & SHA-256 hash."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from local_study_agent.freeze import (
    DEFAULT_FROZEN_YAML_REL,
    DEFAULT_MANIFEST_REL,
    verify_frozen_manifest,
    write_frozen_manifest,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze or verify LocalStudyAgent PR5 experiment config manifest.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--write",
        action="store_true",
        help="Compute and write configs/frozen_experiment_manifest.json from live frozen config & prompts.",
    )
    group.add_argument(
        "--verify",
        action="store_true",
        help="Verify configs/frozen_experiment_manifest.json matches live config, prompts, and datasets.",
    )
    parser.add_argument("--config", type=str, default=DEFAULT_FROZEN_YAML_REL, help="Frozen YAML path.")
    parser.add_argument("--manifest", type=str, default=DEFAULT_MANIFEST_REL, help="Frozen manifest JSON path.")
    parser.add_argument("--json", action="store_true", help="Output JSON summary.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent

    if args.write:
        out_path, snap = write_frozen_manifest(
            project_root,
            frozen_yaml_rel=args.config,
            manifest_rel=args.manifest,
        )
        if args.json:
            print(
                json.dumps(
                    {
                        "action": "write",
                        "manifest_path": str(out_path),
                        "freeze_version": snap["freeze_version"],
                        "frozen_config_sha256": snap["frozen_config_sha256"],
                        "prompt_templates_sha256": snap["prompt_templates_sha256"],
                        "dataset_hashes": snap["dataset_hashes"],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return
        print(f"Wrote frozen PR5 manifest to {out_path}")
        print(f"Freeze Version         : {snap['freeze_version']}")
        print(f"Frozen Config SHA-256  : {snap['frozen_config_sha256']}")
        print(f"Prompt Bundle SHA-256  : {snap['prompt_templates_sha256']}")
        print(f"Test60 Dataset SHA-256 : {snap['dataset_hashes']['benchmarks/test_tasks_60.json']}")
        return

    ok, mismatches, live = verify_frozen_manifest(
        project_root,
        frozen_yaml_rel=args.config,
        manifest_rel=args.manifest,
    )
    if args.json:
        print(
            json.dumps(
                {
                    "action": "verify",
                    "verified": ok,
                    "mismatches": mismatches,
                    "freeze_version": live["freeze_version"],
                    "frozen_config_sha256": live["frozen_config_sha256"],
                    "prompt_templates_sha256": live["prompt_templates_sha256"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        status = "OK" if ok else "MISMATCH"
        print(f"Frozen PR5 Config Verification: {status}")
        print(f"Freeze Version         : {live['freeze_version']}")
        print(f"Frozen Config SHA-256  : {live['frozen_config_sha256']}")
        print(f"Prompt Bundle SHA-256  : {live['prompt_templates_sha256']}")
        if mismatches:
            print("Mismatches:")
            for m in mismatches:
                print(f"  - {m}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()

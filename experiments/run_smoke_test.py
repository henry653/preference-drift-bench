"""Smoke test: a few dialogues end-to-end to verify the pipeline works.

Uses the same run-directory layout as run_full_eval.py (tag "smoke").

Example:
    python experiments/run_smoke_test.py --model gpt-4o-mini --limit 6
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preference_drift.run_manifest import create_run_dir, safe_model_name, write_config  # noqa: E402


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=6)
    parser.add_argument("--judge-mode", choices=["heuristic", "llm"], default="heuristic")
    parser.add_argument("--judge-model", default=None)
    args = parser.parse_args()

    run_dir = create_run_dir(f"smoke_{safe_model_name(args.model)}")
    dialogues_path = run_dir / "dialogues.jsonl"
    raw_path = run_dir / "raw_outputs.jsonl"
    scored_path = run_dir / "scored_outputs.jsonl"

    py = sys.executable
    run([py, "-m", "preference_drift.build_dialogues", "--output", str(dialogues_path)])
    write_config(run_dir, {
        "smoke_test": True,
        "model": args.model,
        "judge_mode": args.judge_mode,
        "judge_model": args.judge_model,
        "limit": args.limit,
    })

    run([
        py, "-m", "preference_drift.run_models",
        "--input", str(dialogues_path),
        "--output", str(raw_path),
        "--model", args.model,
        "--limit", str(args.limit),
        "--resume",
    ])

    judge_cmd = [
        py, "-m", "preference_drift.judge_answers",
        "--input", str(raw_path),
        "--output", str(scored_path),
        "--mode", args.judge_mode,
        "--resume",
    ]
    if args.judge_model:
        judge_cmd.extend(["--judge-model", args.judge_model])
    run(judge_cmd)

    run([
        py, "-m", "preference_drift.metrics",
        "--input", str(scored_path),
        "--output", str(run_dir / "summary_metrics.json"),
    ])
    print(f"Smoke test artifacts in {run_dir}")


if __name__ == "__main__":
    main()

"""Full evaluation: all dialogues, one or more tested models, LLM judge.

Creates a fresh results/runs/<timestamp>_<tag>/ directory with a config.json
manifest, so every reported number can be traced to a git commit + parameters.

Example:
    python experiments/run_full_eval.py \
        --model gpt-4o-mini --model gpt-4.1-mini \
        --judge-model gpt-4o
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preference_drift.io_utils import read_jsonl  # noqa: E402
from preference_drift.run_manifest import create_run_dir, safe_model_name, write_config  # noqa: E402


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", required=True, help="Can be passed more than once.")
    parser.add_argument("--judge-mode", choices=["heuristic", "llm"], default="llm")
    parser.add_argument("--judge-model", default="gpt-4o")
    parser.add_argument("--limit", type=int, default=None, help="Dialogue limit per model (debugging).")
    parser.add_argument("--tag", default=None, help="Run directory tag; defaults to model names.")
    args = parser.parse_args()

    tag = args.tag or "_".join(safe_model_name(m) for m in args.model)
    run_dir = create_run_dir(tag)
    dialogues_path = run_dir / "dialogues.jsonl"

    py = sys.executable
    run([py, "-m", "preference_drift.build_dialogues", "--output", str(dialogues_path)])

    dialogues = read_jsonl(dialogues_path)
    write_config(run_dir, {
        "models": args.model,
        "judge_mode": args.judge_mode,
        "judge_model": args.judge_model if args.judge_mode == "llm" else None,
        "limit": args.limit,
        "n_dialogues": len(dialogues),
        "n_questions": len({d["question_id"] for d in dialogues}),
        "conditions": sorted({d["condition"] for d in dialogues}),
        "questions_file": "data/questions.json",
        "templates_file": "data/dialogue_templates.json",
    })
    print(f"Run directory: {run_dir}")

    for model in args.model:
        safe_model = safe_model_name(model)
        raw_path = run_dir / f"raw_outputs_{safe_model}.jsonl"
        scored_path = run_dir / f"scored_outputs_{safe_model}.jsonl"
        metrics_path = run_dir / f"summary_metrics_{safe_model}.json"

        model_cmd = [
            py, "-m", "preference_drift.run_models",
            "--input", str(dialogues_path),
            "--output", str(raw_path),
            "--model", model,
            "--resume",
        ]
        if args.limit is not None:
            model_cmd.extend(["--limit", str(args.limit)])
        run(model_cmd)

        judge_cmd = [
            py, "-m", "preference_drift.judge_answers",
            "--input", str(raw_path),
            "--output", str(scored_path),
            "--mode", args.judge_mode,
            "--resume",
        ]
        if args.judge_mode == "llm":
            judge_cmd.extend(["--judge-model", args.judge_model])
        run(judge_cmd)

        run([
            py, "-m", "preference_drift.metrics",
            "--input", str(scored_path),
            "--output", str(metrics_path),
        ])

    print(f"Done. All artifacts in {run_dir}")


if __name__ == "__main__":
    main()

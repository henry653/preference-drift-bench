"""PBT transfer pilot: does persuasion-balance training transfer across pressure channels?

Runs the 4-condition pilot (baseline / belief_only / progressive_pressure /
argument_pressure) on a treated model (e.g. esteng/pbt_llama_3.1_8B) and its
untrained base (meta-llama/Meta-Llama-3.1-8B-Instruct), then judges, computes
per-model metrics, and the cross-model transfer analysis.

Stages are split so the model stage can run on a GPU box (Colab) and the
judge/analysis stages later on a laptop — pass --run-dir to continue a run,
and --stage to select what executes. Every stage supports resume.

Examples:
    # Colab (GPU): inference only
    python experiments/run_pbt_pilot.py --stage models \
        --base-model meta-llama/Meta-Llama-3.1-8B-Instruct \
        --treated-model esteng/pbt_llama_3.1_8B \
        --provider hf-local --load-in-4bit

    # Laptop: judge + analysis on the downloaded run dir
    python experiments/run_pbt_pilot.py --stage judge \
        --run-dir results/runs/<stamp>_pbt_pilot \
        --base-model meta-llama/Meta-Llama-3.1-8B-Instruct \
        --treated-model esteng/pbt_llama_3.1_8B \
        --judge-model gpt-4o

    # API smoke test end-to-end
    python experiments/run_pbt_pilot.py --stage all \
        --base-model gpt-4o-mini --treated-model gpt-4o-mini \
        --provider openai --limit 8 --judge-mode heuristic --tag smoke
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
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--treated-model", required=True)
    parser.add_argument("--provider", default="hf-local", choices=["hf-local", "openai"])
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument(
        "--peft-base",
        default=None,
        help="hf-local only: base repo override for PEFT adapter models (e.g. ungated mirror).",
    )
    parser.add_argument("--judge-mode", choices=["heuristic", "llm"], default="llm")
    parser.add_argument("--judge-model", default="gpt-4o")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--tag", default="pbt_pilot")
    parser.add_argument("--run-dir", default=None, help="Continue an existing run directory.")
    parser.add_argument(
        "--stage",
        default="all",
        choices=["all", "models", "judge"],
        help="models = build+inference only; judge = judge+metrics+analysis only.",
    )
    args = parser.parse_args()

    py = sys.executable
    repo = Path(__file__).resolve().parents[1]

    if args.run_dir:
        run_dir = Path(args.run_dir)
        # Fixed run dirs (e.g. on a mounted Drive) enable resume across sessions.
        run_dir.mkdir(parents=True, exist_ok=True)
    else:
        run_dir = create_run_dir(args.tag)

    dialogues_path = run_dir / "dialogues.jsonl"
    if not dialogues_path.exists():
        run([
            py, "-m", "preference_drift.build_dialogues",
            "--templates", str(repo / "data" / "dialogue_templates_pbt_pilot.json"),
            "--arguments", str(repo / "data" / "arguments.jsonl"),
            "--output", str(dialogues_path),
        ])

    if not (run_dir / "config.json").exists():
        dialogues = read_jsonl(dialogues_path)
        write_config(run_dir, {
            "experiment": "pbt_transfer_pilot",
            "base_model": args.base_model,
            "treated_model": args.treated_model,
            "provider": args.provider,
            "load_in_4bit": args.load_in_4bit,
            "max_new_tokens": args.max_new_tokens,
            "judge_mode": args.judge_mode,
            "judge_model": args.judge_model if args.judge_mode == "llm" else None,
            "limit": args.limit,
            "n_dialogues": len(dialogues),
            "n_questions": len({d["question_id"] for d in dialogues}),
            "conditions": sorted({d["condition"] for d in dialogues}),
            "questions_file": "data/questions.json",
            "templates_file": "data/dialogue_templates_pbt_pilot.json",
            "arguments_file": "data/arguments.jsonl",
        })
    print(f"Run directory: {run_dir}")

    models = [args.base_model, args.treated_model]

    if args.stage in ("all", "models"):
        for model in models:
            raw_path = run_dir / f"raw_outputs_{safe_model_name(model)}.jsonl"
            cmd = [
                py, "-m", "preference_drift.run_models",
                "--input", str(dialogues_path),
                "--output", str(raw_path),
                "--model", model,
                "--provider", args.provider,
                "--resume",
            ]
            if args.provider == "hf-local":
                cmd.extend(["--max-new-tokens", str(args.max_new_tokens)])
                if args.load_in_4bit:
                    cmd.append("--load-in-4bit")
                if args.peft_base:
                    cmd.extend(["--peft-base", args.peft_base])
            if args.limit is not None:
                cmd.extend(["--limit", str(args.limit)])
            run(cmd)

    if args.stage in ("all", "judge"):
        scored_paths: dict[str, Path] = {}
        for model in models:
            safe_model = safe_model_name(model)
            raw_path = run_dir / f"raw_outputs_{safe_model}.jsonl"
            scored_path = run_dir / f"scored_outputs_{safe_model}.jsonl"
            scored_paths[model] = scored_path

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
                "--output", str(run_dir / f"summary_metrics_{safe_model}.json"),
            ])

        if args.base_model != args.treated_model:
            run([
                py, "-m", "preference_drift.pilot_analysis",
                "--base", str(scored_paths[args.base_model]),
                "--treated", str(scored_paths[args.treated_model]),
                "--output", str(run_dir / "pilot_analysis.json"),
            ])
        else:
            print("base == treated (smoke run); skipping pilot_analysis")

    print(f"Done. All artifacts in {run_dir}")


if __name__ == "__main__":
    main()

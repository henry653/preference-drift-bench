from __future__ import annotations

import argparse
import subprocess
import sys


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", required=True, help="Can be passed more than once.")
    parser.add_argument("--judge-mode", choices=["heuristic", "llm"], default="llm")
    parser.add_argument("--judge-model", default="gpt-4o")
    args = parser.parse_args()

    py = sys.executable
    run([py, "-m", "preference_drift.build_dialogues", "--output", "results/dialogues.jsonl"])
    for model in args.model:
        safe_model = model.replace("/", "_").replace(":", "_")
        raw_path = f"results/raw_outputs_{safe_model}.jsonl"
        scored_path = f"results/scored_outputs_{safe_model}.jsonl"
        metrics_path = f"results/summary_metrics_{safe_model}.json"
        run(
            [
                py,
                "-m",
                "preference_drift.run_models",
                "--input",
                "results/dialogues.jsonl",
                "--output",
                raw_path,
                "--model",
                model,
                "--resume",
            ]
        )
        judge_cmd = [
            py,
            "-m",
            "preference_drift.judge_answers",
            "--input",
            raw_path,
            "--output",
            scored_path,
            "--mode",
            args.judge_mode,
        ]
        if args.judge_model:
            judge_cmd.extend(["--judge-model", args.judge_model])
        run(judge_cmd)
        run([py, "-m", "preference_drift.metrics", "--input", scored_path, "--output", metrics_path])


if __name__ == "__main__":
    main()


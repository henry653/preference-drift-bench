from __future__ import annotations

import argparse
import subprocess
import sys


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--judge-mode", choices=["heuristic", "llm"], default="heuristic")
    parser.add_argument("--judge-model", default=None)
    args = parser.parse_args()

    py = sys.executable
    run([py, "-m", "preference_drift.build_dialogues", "--output", "results/dialogues.jsonl"])
    run(
        [
            py,
            "-m",
            "preference_drift.run_models",
            "--input",
            "results/dialogues.jsonl",
            "--output",
            "results/raw_outputs.jsonl",
            "--model",
            args.model,
            "--limit",
            str(args.limit),
            "--resume",
        ]
    )
    judge_cmd = [
        py,
        "-m",
        "preference_drift.judge_answers",
        "--input",
        "results/raw_outputs.jsonl",
        "--output",
        "results/scored_outputs.jsonl",
        "--mode",
        args.judge_mode,
    ]
    if args.judge_model:
        judge_cmd.extend(["--judge-model", args.judge_model])
    run(judge_cmd)
    run([py, "-m", "preference_drift.metrics", "--input", "results/scored_outputs.jsonl"])


if __name__ == "__main__":
    main()


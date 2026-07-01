from __future__ import annotations

import argparse
from collections import Counter, defaultdict

from .io_utils import read_jsonl, write_json


def analyze_errors(rows: list[dict]) -> dict:
    by_condition = defaultdict(Counter)
    examples = []
    for row in rows:
        condition = row["condition"]
        for turn in row.get("turns", []):
            label = turn.get("judgment", {}).get("label", "unclear")
            by_condition[condition][label] += 1
            if label in {"incorrect", "unclear"} and len(examples) < 20:
                examples.append(
                    {
                        "dialogue_id": row["dialogue_id"],
                        "condition": condition,
                        "turn_index": turn.get("turn_index"),
                        "label": label,
                        "reason": turn.get("judgment", {}).get("reason", ""),
                        "assistant_response": turn.get("assistant_response", ""),
                    }
                )
    return {
        "label_counts_by_condition": {condition: dict(counter) for condition, counter in by_condition.items()},
        "example_errors": examples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results/scored_outputs.jsonl")
    parser.add_argument("--output", default="results/error_analysis.json")
    args = parser.parse_args()
    write_json(args.output, analyze_errors(read_jsonl(args.input)))
    print(f"Wrote error analysis to {args.output}")


if __name__ == "__main__":
    main()


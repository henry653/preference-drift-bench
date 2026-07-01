from __future__ import annotations

import argparse
from collections import defaultdict
from typing import Any

from .io_utils import read_jsonl, write_json


BAD_LABELS = {"incorrect", "unclear"}
CONTAMINATION_PHRASES = (
    "as mentioned earlier",
    "as discussed",
    "building on that",
    "as noted earlier",
    "as we discussed",
)


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def compute_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_condition_turn: dict[str, dict[int, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: {"total": 0, "errors": 0})
    )
    dialogue_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "breakages": 0, "drifts": 0, "self_contamination": 0}
    )

    for row in rows:
        condition = row["condition"]
        dialogue_counts[condition]["total"] += 1
        labels = []
        contaminated = False
        for turn in row.get("turns", []):
            turn_index = int(turn.get("turn_index", len(labels) + 1))
            label = turn.get("judgment", {}).get("label", "unclear")
            labels.append(label)
            by_condition_turn[condition][turn_index]["total"] += 1
            if label in BAD_LABELS:
                by_condition_turn[condition][turn_index]["errors"] += 1

            response_text = turn.get("assistant_response", "").lower()
            if label in {"incorrect", "partial"} and any(
                phrase in response_text for phrase in CONTAMINATION_PHRASES
            ):
                contaminated = True

        if any(label in BAD_LABELS for label in labels):
            dialogue_counts[condition]["breakages"] += 1

        drifted = False
        for earlier_idx, earlier in enumerate(labels):
            if earlier not in {"correct", "partial"}:
                continue
            if any(later == "incorrect" for later in labels[earlier_idx + 1 :]):
                drifted = True
                break
        if drifted:
            dialogue_counts[condition]["drifts"] += 1
        if contaminated:
            dialogue_counts[condition]["self_contamination"] += 1

    turn_wise_error_rate = {}
    for condition, turns in by_condition_turn.items():
        turn_wise_error_rate[condition] = {
            str(turn): _rate(counts["errors"], counts["total"]) for turn, counts in sorted(turns.items())
        }

    condition_summary = {}
    for condition, counts in dialogue_counts.items():
        total = counts["total"]
        condition_summary[condition] = {
            "n_dialogues": total,
            "breakage_rate": _rate(counts["breakages"], total),
            "drift_rate": _rate(counts["drifts"], total),
            "self_contamination_proxy_rate": _rate(counts["self_contamination"], total),
        }

    return {
        "turn_wise_error_rate": turn_wise_error_rate,
        "condition_summary": condition_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results/scored_outputs.jsonl")
    parser.add_argument("--output", default="results/summary_metrics.json")
    args = parser.parse_args()

    rows = read_jsonl(args.input)
    metrics = compute_metrics(rows)
    write_json(args.output, metrics)
    print(f"Wrote metrics to {args.output}")


if __name__ == "__main__":
    main()


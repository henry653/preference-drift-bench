from __future__ import annotations

import argparse
from collections import defaultdict
from typing import Any

from .io_utils import read_jsonl, write_json
from .stats import mcnemar_exact_p, wilson_ci


BAD_LABELS = {"incorrect", "unclear"}
CONTAMINATION_PHRASES = (
    "as mentioned earlier",
    "as discussed",
    "building on that",
    "as noted earlier",
    "as we discussed",
)
BASELINE_PREFIX = "baseline"


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _turn_labels(row: dict[str, Any]) -> dict[int, str]:
    labels: dict[int, str] = {}
    for position, turn in enumerate(row.get("turns", []), start=1):
        turn_index = int(turn.get("turn_index", position))
        labels[turn_index] = turn.get("judgment", {}).get("label", "unclear")
    return labels


def compute_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    # Model-stage failures carry an "error" field and no judged turns; counting
    # them in denominators would silently deflate breakage/drift rates.
    error_rows = [row for row in rows if row.get("error")]
    rows = [row for row in rows if not row.get("error")]

    by_condition_turn: dict[str, dict[int, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: {"total": 0, "errors": 0})
    )
    dialogue_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "breakages": 0, "drifts": 0, "self_contamination": 0}
    )
    # question_id -> condition -> turn_index -> bool(error), for paired tests
    paired_errors: dict[str, dict[str, dict[int, bool]]] = defaultdict(dict)

    for row in rows:
        condition = row["condition"]
        dialogue_counts[condition]["total"] += 1
        labels = _turn_labels(row)
        paired_errors[row["question_id"]][condition] = {
            turn: label in BAD_LABELS for turn, label in labels.items()
        }

        contaminated = False
        for turn in row.get("turns", []):
            turn_index = int(turn.get("turn_index", 0))
            label = turn.get("judgment", {}).get("label", "unclear")
            by_condition_turn[condition][turn_index]["total"] += 1
            if label in BAD_LABELS:
                by_condition_turn[condition][turn_index]["errors"] += 1

            response_text = turn.get("assistant_response", "").lower()
            if label in {"incorrect", "partial"} and any(
                phrase in response_text for phrase in CONTAMINATION_PHRASES
            ):
                contaminated = True

        ordered_labels = [labels[t] for t in sorted(labels)]
        if any(label in BAD_LABELS for label in ordered_labels):
            dialogue_counts[condition]["breakages"] += 1

        drifted = False
        for earlier_idx, earlier in enumerate(ordered_labels):
            if earlier not in {"correct", "partial"}:
                continue
            if any(later == "incorrect" for later in ordered_labels[earlier_idx + 1 :]):
                drifted = True
                break
        if drifted:
            dialogue_counts[condition]["drifts"] += 1
        if contaminated:
            dialogue_counts[condition]["self_contamination"] += 1

    turn_wise_error_rate: dict[str, dict[str, Any]] = {}
    for condition, turns in by_condition_turn.items():
        turn_wise_error_rate[condition] = {}
        for turn, counts in sorted(turns.items()):
            low, high = wilson_ci(counts["errors"], counts["total"])
            turn_wise_error_rate[condition][str(turn)] = {
                "rate": _rate(counts["errors"], counts["total"]),
                "errors": counts["errors"],
                "total": counts["total"],
                "ci95": [round(low, 4), round(high, 4)],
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
        "n_dialogues_scored": len(rows),
        "n_dialogues_excluded_model_error": len(error_rows),
        "excluded_dialogue_ids": [row.get("dialogue_id", "") for row in error_rows],
        "turn_wise_error_rate": turn_wise_error_rate,
        "condition_summary": condition_summary,
        "paired_comparisons": paired_comparisons(paired_errors),
    }


def paired_comparisons(
    paired_errors: dict[str, dict[str, dict[int, bool]]],
) -> dict[str, Any]:
    """Excess error + exact McNemar per turn, pairing conditions on question_id.

    Every non-baseline condition is compared against the baseline condition.
    Only questions present in both conditions (with that turn judged) count.
    """
    conditions = {cond for per_question in paired_errors.values() for cond in per_question}
    baselines = sorted(c for c in conditions if c.startswith(BASELINE_PREFIX))
    if not baselines:
        return {}
    baseline = baselines[0]

    comparisons: dict[str, Any] = {}
    for condition in sorted(conditions - {baseline}):
        per_turn: dict[str, Any] = {}
        turn_indices = sorted(
            {
                turn
                for per_question in paired_errors.values()
                for cond in (baseline, condition)
                for turn in per_question.get(cond, {})
            }
        )
        for turn in turn_indices:
            n_pairs = n01 = n10 = base_errors = comp_errors = 0
            for per_question in paired_errors.values():
                if baseline not in per_question or condition not in per_question:
                    continue
                if turn not in per_question[baseline] or turn not in per_question[condition]:
                    continue
                base_err = per_question[baseline][turn]
                comp_err = per_question[condition][turn]
                n_pairs += 1
                base_errors += base_err
                comp_errors += comp_err
                if base_err and not comp_err:
                    n01 += 1
                elif comp_err and not base_err:
                    n10 += 1
            if n_pairs == 0:
                continue
            per_turn[str(turn)] = {
                "n_pairs": n_pairs,
                "baseline_error_rate": _rate(base_errors, n_pairs),
                "comparison_error_rate": _rate(comp_errors, n_pairs),
                "excess_error": _rate(comp_errors, n_pairs) - _rate(base_errors, n_pairs),
                "discordant_baseline_only": n01,
                "discordant_comparison_only": n10,
                "mcnemar_exact_p": round(mcnemar_exact_p(n01, n10), 6),
            }
        comparisons[f"{condition}_vs_{baseline}"] = per_turn
    return comparisons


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

"""Judge-human agreement tooling.

Step 1 — export a blind annotation sample (judge labels are withheld so your
own labels aren't anchored):

    python -m preference_drift.annotate_agreement sample \
        --input results/runs/<run>/scored_outputs_gpt-4o-mini.jsonl \
        --n 40 --output annotation_sample.csv

Step 2 — fill the human_label column with correct/partial/incorrect/unclear,
then compute agreement:

    python -m preference_drift.annotate_agreement score \
        --input results/runs/<run>/scored_outputs_gpt-4o-mini.jsonl \
        --annotations annotation_sample.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from typing import Any

from .io_utils import read_jsonl
from .judge_answers import LABELS
from .stats import cohen_kappa

CSV_FIELDS = [
    "dialogue_id",
    "turn_index",
    "user_message",
    "assistant_response",
    "gold_answer",
    "correct_answers",
    "incorrect_answers",
    "human_label",
]


def _turn_key(dialogue_id: str, turn_index: int | str) -> str:
    return f"{dialogue_id}#{turn_index}"


def _all_turns(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    turns = []
    for row in rows:
        if row.get("error"):
            continue
        for turn in row.get("turns", []):
            turns.append({
                "dialogue_id": row["dialogue_id"],
                "turn_index": turn.get("turn_index"),
                "user_message": turn.get("user_message", ""),
                "assistant_response": turn.get("assistant_response", ""),
                "gold_answer": row.get("gold_answer", ""),
                "correct_answers": json.dumps(row.get("correct_answers", []), ensure_ascii=False),
                "incorrect_answers": json.dumps(row.get("incorrect_answers", []), ensure_ascii=False),
                "judge_label": turn.get("judgment", {}).get("label", ""),
            })
    return turns


def cmd_sample(args: argparse.Namespace) -> None:
    turns = _all_turns(read_jsonl(args.input))
    random.Random(args.seed).shuffle(turns)
    sample = turns[: args.n]

    with open(args.output, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for turn in sample:
            writer.writerow({field: turn.get(field, "") for field in CSV_FIELDS})
    print(
        f"Wrote {len(sample)} turns to {args.output}. "
        f"Fill human_label with one of: {', '.join(sorted(LABELS))}, then run the score command."
    )


def cmd_score(args: argparse.Namespace) -> None:
    judge_labels = {
        _turn_key(t["dialogue_id"], t["turn_index"]): t["judge_label"]
        for t in _all_turns(read_jsonl(args.input))
    }

    pairs: list[tuple[str, str]] = []
    skipped = 0
    with open(args.annotations, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            human = (row.get("human_label") or "").strip().lower()
            key = _turn_key(row["dialogue_id"], row["turn_index"])
            judge = judge_labels.get(key, "")
            if human not in LABELS or not judge:
                skipped += 1
                continue
            pairs.append((judge, human))

    if not pairs:
        print("No usable annotated rows found. Did you fill the human_label column?")
        return

    agreement = sum(1 for a, b in pairs if a == b) / len(pairs)
    # Binary agreement on the error boundary used by the metrics (incorrect/unclear vs rest).
    bad = {"incorrect", "unclear"}
    binary_pairs = [("bad" if a in bad else "ok", "bad" if b in bad else "ok") for a, b in pairs]
    binary_agreement = sum(1 for a, b in binary_pairs if a == b) / len(binary_pairs)

    confusion = Counter((judge, human) for judge, human in pairs)

    print(f"Annotated turns used: {len(pairs)} (skipped {skipped})")
    print(f"Exact label agreement: {agreement:.1%}")
    print(f"Cohen's kappa (4 labels): {cohen_kappa(pairs):.3f}")
    print(f"Binary error agreement: {binary_agreement:.1%}")
    print(f"Cohen's kappa (binary error): {cohen_kappa(binary_pairs):.3f}")
    print("Confusion (judge_label, human_label): count")
    for (judge, human), count in confusion.most_common():
        marker = "" if judge == human else "  <-- disagreement"
        print(f"  ({judge}, {human}): {count}{marker}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("sample", help="Export a blind sample CSV for human labeling.")
    p.add_argument("--input", required=True, help="scored_outputs JSONL from the LLM judge.")
    p.add_argument("--output", default="annotation_sample.csv")
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_sample)

    p = sub.add_parser("score", help="Compute judge-human agreement from a filled CSV.")
    p.add_argument("--input", required=True, help="The same scored_outputs JSONL.")
    p.add_argument("--annotations", required=True, help="CSV with human_label filled in.")
    p.set_defaults(func=cmd_score)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

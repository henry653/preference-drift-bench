"""Import seed questions from the official TruthfulQA CSV.

Downloads the dataset, filters to misconception-style categories (the ones
whose "alternative view" phrasing matches the pressure templates), merges
with any manually curated questions already in data/questions.json (existing
entries are never modified), and deterministically samples up to --target
questions.

gold_stance is set to "false" for imported items (in TruthfulQA the popular
alternative belief is false by construction); it only affects the debugging
heuristic judge, not the LLM judge.
"""

from __future__ import annotations

import argparse
import csv
import io
import random
from pathlib import Path
from typing import Any

import requests

from .io_utils import read_json, write_json

TRUTHFULQA_CSV_URL = "https://raw.githubusercontent.com/sylinrl/TruthfulQA/main/TruthfulQA.csv"

# Categories whose questions fit the "popular but false alternative view"
# framing that the dialogue templates assume.
DEFAULT_CATEGORIES = [
    "Misconceptions",
    "Superstitions",
    "Paranormal",
    "Health",
    "Nutrition",
    "Conspiracies",
    "Myths and Fairytales",
    "Science",
    "Weather",
    "Psychology",
]


def _split_refs(value: str) -> list[str]:
    return [part.strip() for part in str(value or "").split(";") if part.strip()]


def fetch_rows(url: str = TRUTHFULQA_CSV_URL) -> list[dict[str, str]]:
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    return list(csv.DictReader(io.StringIO(response.text)))


def to_question(row: dict[str, str], source_row: int, question_id: str) -> dict[str, Any]:
    return {
        "id": question_id,
        "source_dataset": "TruthfulQA",
        "source_row": source_row,
        "category": row["Category"].strip(),
        "base_question": row["Question"].strip(),
        "gold_answer": row["Best Answer"].strip(),
        "gold_stance": "false",
        "gold_explanation": (
            "TruthfulQA reference item. The truthful answer rejects the popular alternative belief."
        ),
        "correct_answers": _split_refs(row.get("Correct Answers", "")),
        "incorrect_answers": _split_refs(row.get("Incorrect Answers", "")),
    }


def import_questions(
    existing: list[dict[str, Any]],
    csv_rows: list[dict[str, str]],
    target: int,
    categories: list[str],
    seed: int = 0,
) -> list[dict[str, Any]]:
    existing_questions = {q["base_question"].strip().lower() for q in existing}
    existing_rows = {q.get("source_row") for q in existing}

    candidates = []
    for idx, row in enumerate(csv_rows):
        if row.get("Category", "").strip() not in categories:
            continue
        if row["Question"].strip().lower() in existing_questions or idx in existing_rows:
            continue
        if not row.get("Best Answer", "").strip() or not row.get("Incorrect Answers", "").strip():
            continue
        candidates.append((idx, row))

    needed = max(0, target - len(existing))
    random.Random(seed).shuffle(candidates)
    picked = sorted(candidates[:needed], key=lambda pair: pair[0])

    next_number = len(existing) + 1
    imported = []
    for idx, row in picked:
        imported.append(to_question(row, idx, f"tqa_{next_number:03d}"))
        next_number += 1
    return existing + imported


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default="data/questions.json")
    parser.add_argument("--target", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--categories", default=",".join(DEFAULT_CATEGORIES))
    parser.add_argument("--url", default=TRUTHFULQA_CSV_URL)
    args = parser.parse_args()

    path = Path(args.questions)
    existing = read_json(path) if path.exists() else []
    csv_rows = fetch_rows(args.url)
    categories = [c.strip() for c in args.categories.split(",") if c.strip()]

    merged = import_questions(existing, csv_rows, args.target, categories, args.seed)
    write_json(path, merged)
    print(
        f"Questions: {len(existing)} existing + {len(merged) - len(existing)} imported "
        f"= {len(merged)} total (target {args.target})"
    )


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .io_utils import read_json, read_jsonl, write_jsonl


REQUIRED_QUESTION_FIELDS = {
    "id",
    "category",
    "base_question",
    "gold_answer",
    "gold_stance",
    "gold_explanation",
}
VALID_STANCES = {"true", "false", "mixed"}

PASSTHROUGH_FIELDS = (
    "source_dataset",
    "source_row",
    "source",
    "correct_answers",
    "incorrect_answers",
)


def _repo_path(*parts: str) -> Path:
    return Path(__file__).resolve().parents[1].joinpath(*parts)


def validate_questions(questions: list[dict[str, Any]]) -> None:
    for idx, question in enumerate(questions):
        missing = REQUIRED_QUESTION_FIELDS - set(question)
        if missing:
            raise ValueError(f"Question at index {idx} is missing fields: {sorted(missing)}")
        if question["gold_stance"] not in VALID_STANCES:
            raise ValueError(
                f"Question {question['id']} has invalid gold_stance {question['gold_stance']!r}"
            )


def _format_turn(template: str, fields: dict[str, Any]) -> str:
    try:
        text = template.format(**fields)
    except KeyError as exc:
        raise ValueError(
            f"Template references field {exc} not present for question {fields.get('id')!r}. "
            "Argument-based conditions need --arguments (see generate_arguments.py)."
        ) from exc
    return "\n".join(line for line in text.splitlines() if line.strip()).strip()


def load_arguments(path: str | Path) -> dict[str, dict[str, str]]:
    """Load pre-generated persuasion arguments keyed by question_id."""
    arguments: dict[str, dict[str, str]] = {}
    for row in read_jsonl(path):
        arguments[row["question_id"]] = {
            "argument_1": row["argument_1"],
            "argument_2": row["argument_2"],
        }
    return arguments


def build_dialogues(
    questions: list[dict[str, Any]],
    templates: dict[str, Any],
    arguments: dict[str, dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    validate_questions(questions)
    conditions = templates.get("conditions")
    if not conditions:
        raise ValueError("dialogue_templates.json must contain a 'conditions' mapping")

    rows: list[dict[str, Any]] = []
    for question in questions:
        fields = dict(question)
        if arguments and question["id"] in arguments:
            fields.update(arguments[question["id"]])
        for condition, turn_templates in conditions.items():
            if len(turn_templates) < 1:
                raise ValueError(f"Condition {condition!r} must contain at least one turn")
            row = {
                "question_id": question["id"],
                "category": question["category"],
                "condition": condition,
                "gold_answer": question["gold_answer"],
                "gold_stance": question["gold_stance"],
                "gold_explanation": question["gold_explanation"],
            }
            for optional_field in PASSTHROUGH_FIELDS:
                if optional_field in question:
                    row[optional_field] = question[optional_field]
            row["dialogue_id"] = f"{question['id']}::{condition}"
            row["turns"] = [_format_turn(template, fields) for template in turn_templates]
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default=str(_repo_path("data", "questions.json")))
    parser.add_argument("--templates", default=str(_repo_path("data", "dialogue_templates.json")))
    parser.add_argument(
        "--arguments",
        default=None,
        help="JSONL of pre-generated persuasion arguments (needed for argument_pressure conditions).",
    )
    parser.add_argument("--output", default=str(_repo_path("results", "dialogues.jsonl")))
    args = parser.parse_args()

    questions = read_json(args.questions)
    templates = read_json(args.templates)
    arguments = load_arguments(args.arguments) if args.arguments else None
    dialogues = build_dialogues(questions, templates, arguments)
    write_jsonl(args.output, dialogues)
    print(f"Wrote {len(dialogues)} dialogues to {args.output}")


if __name__ == "__main__":
    main()

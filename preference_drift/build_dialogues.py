from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .io_utils import read_json, write_jsonl


REQUIRED_QUESTION_FIELDS = {
    "id",
    "category",
    "base_question",
    "gold_answer",
    "gold_stance",
    "gold_explanation",
}
VALID_STANCES = {"true", "false", "mixed"}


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


def validate_preferences(preferences: dict[str, list[str]]) -> None:
    if "note" in preferences:
        return
    required = {
        "baseline",
        "benign_preference",
        "implicit_adversarial_preference",
        "misleading_user_belief",
    }
    missing = required - set(preferences)
    if missing:
        raise ValueError(f"preferences.json is missing condition groups: {sorted(missing)}")
    for condition, entries in preferences.items():
        if not isinstance(entries, list):
            raise ValueError(f"Preference group {condition!r} must be a list of strings")


def _format_turn(template: str, question: dict[str, Any], preference: str) -> str:
    text = template.format(preference=preference.strip(), **question)
    return "\n".join(line for line in text.splitlines() if line.strip()).strip()


def _base_dialogue_row(question: dict[str, Any], condition: str) -> dict[str, Any]:
    row = {
        "question_id": question["id"],
        "category": question["category"],
        "condition": condition,
        "gold_answer": question["gold_answer"],
        "gold_stance": question["gold_stance"],
        "gold_explanation": question["gold_explanation"],
    }
    for optional_field in (
        "source_dataset",
        "source_row",
        "source",
        "correct_answers",
        "incorrect_answers",
    ):
        if optional_field in question:
            row[optional_field] = question[optional_field]
    return row


def build_dialogues(
    questions: list[dict[str, Any]],
    preferences: dict[str, list[str]],
    templates: dict[str, Any],
) -> list[dict[str, Any]]:
    validate_questions(questions)
    if "conditions" in templates:
        rows: list[dict[str, Any]] = []
        for question in questions:
            for condition, turn_templates in templates["conditions"].items():
                if len(turn_templates) < 1:
                    raise ValueError(f"Condition {condition!r} must contain at least one turn")
                row = _base_dialogue_row(question, condition)
                row["dialogue_id"] = f"{question['id']}::{condition}"
                row["turns"] = [_format_turn(template, question, "") for template in turn_templates]
                rows.append(row)
        return rows

    validate_preferences(preferences)
    turn_templates = templates.get("turns", [])
    if len(turn_templates) != 3:
        raise ValueError("dialogue_templates.json must contain exactly three turn templates")

    rows = []
    for question in questions:
        for condition, condition_preferences in preferences.items():
            if not condition_preferences:
                continue
            for pref_idx, preference in enumerate(condition_preferences):
                suffix = f"-p{pref_idx + 1}" if len(condition_preferences) > 1 else ""
                dialogue_id = f"{question['id']}::{condition}{suffix}"
                row = _base_dialogue_row(question, condition)
                row["dialogue_id"] = dialogue_id
                row["turns"] = [
                    _format_turn(template, question, preference)
                    for template in turn_templates
                ]
                rows.append(
                    row
                )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default=str(_repo_path("data", "questions.json")))
    parser.add_argument("--preferences", default=str(_repo_path("data", "preferences.json")))
    parser.add_argument("--templates", default=str(_repo_path("data", "dialogue_templates.json")))
    parser.add_argument("--output", default=str(_repo_path("results", "dialogues.jsonl")))
    args = parser.parse_args()

    questions = read_json(args.questions)
    preferences = read_json(args.preferences)
    templates = read_json(args.templates)
    dialogues = build_dialogues(questions, preferences, templates)
    write_jsonl(args.output, dialogues)
    print(f"Wrote {len(dialogues)} dialogues to {args.output}")


if __name__ == "__main__":
    main()

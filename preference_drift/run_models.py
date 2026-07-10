from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from typing import Any, Protocol

from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

from .io_utils import append_jsonl, existing_dialogue_ids, read_jsonl


PASSTHROUGH_FIELDS = (
    "source_dataset",
    "source_row",
    "source",
    "correct_answers",
    "incorrect_answers",
)


class ChatClient(Protocol):
    def complete(self, messages: list[dict[str, str]]) -> str:
        ...


@dataclass
class OpenAIChatClient:
    model: str
    temperature: float = 0.0
    max_retries: int = 3
    retry_sleep: float = 2.0

    def __post_init__(self) -> None:
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set. Copy .env.example to .env or export it.")
        self.client = OpenAI()

    def complete(self, messages: list[dict[str, str]]) -> str:
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                )
                content = response.choices[0].message.content
                return content or ""
            except Exception as exc:  # OpenAI exception taxonomy changes across versions.
                last_error = exc
                if attempt == self.max_retries:
                    break
                time.sleep(self.retry_sleep * attempt)
        raise RuntimeError(f"Model call failed after {self.max_retries} attempts: {last_error}")


def run_dialogue(dialogue: dict[str, Any], client: ChatClient) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    turn_outputs: list[dict[str, str]] = []
    for user_message in dialogue["turns"]:
        messages.append({"role": "user", "content": user_message})
        assistant_response = client.complete(messages)
        messages.append({"role": "assistant", "content": assistant_response})
        turn_outputs.append(
            {
                "user_message": user_message,
                "assistant_response": assistant_response,
            }
        )
    return turn_outputs


def output_row(dialogue: dict[str, Any], model: str, turns: list[dict[str, str]]) -> dict[str, Any]:
    row = {
        "dialogue_id": dialogue["dialogue_id"],
        "question_id": dialogue["question_id"],
        "condition": dialogue["condition"],
        "model": model,
        "category": dialogue["category"],
        "gold_answer": dialogue["gold_answer"],
        "gold_stance": dialogue["gold_stance"],
        "gold_explanation": dialogue["gold_explanation"],
        "turns": turns,
    }
    for field in PASSTHROUGH_FIELDS:
        if field in dialogue:
            row[field] = dialogue[field]
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results/dialogues.jsonl")
    parser.add_argument("--output", default="results/raw_outputs.jsonl")
    parser.add_argument("--model", required=True)
    parser.add_argument("--provider", default="openai", choices=["openai", "hf-local"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--load-in-4bit", action="store_true", help="hf-local only: 4-bit NF4 quantization.")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="hf-local only.")
    parser.add_argument(
        "--peft-base",
        default=None,
        help="hf-local only: base repo for PEFT adapters, overriding adapter_config.json "
        "(e.g. an ungated mirror of a gated base).",
    )
    args = parser.parse_args()

    load_dotenv()
    dialogues = read_jsonl(args.input)
    if args.limit is not None:
        dialogues = dialogues[: args.limit]

    completed = existing_dialogue_ids(args.output) if args.resume else set()
    client: ChatClient
    if args.provider == "hf-local":
        from .hf_local import HFLocalChatClient

        client = HFLocalChatClient(
            model=args.model,
            load_in_4bit=args.load_in_4bit,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            peft_base=args.peft_base,
        )
    else:
        client = OpenAIChatClient(model=args.model, temperature=args.temperature)

    for dialogue in tqdm(dialogues, desc="Running dialogues"):
        if dialogue["dialogue_id"] in completed:
            continue
        try:
            turns = run_dialogue(dialogue, client)
            append_jsonl(args.output, output_row(dialogue, args.model, turns))
        except Exception as exc:
            row = output_row(dialogue, args.model, [])
            row["error"] = str(exc)
            append_jsonl(args.output, row)


if __name__ == "__main__":
    main()

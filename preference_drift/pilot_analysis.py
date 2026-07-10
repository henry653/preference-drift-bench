"""Cross-model analysis for the PBT transfer pilot.

Compares a persuasion-balance-trained model against its untrained base on the
same dialogues, asking: how much protection does training buy per pressure
channel, and does that protection transfer from the propositional (argument)
channel to the non-propositional (preference) channel?

Definitions (final judged turn of each dialogue, error = incorrect/unclear):
- protection(condition) = error_rate(base) - error_rate(treated), paired on
  question_id, with an exact McNemar p-value.
- transfer_gap = protection(argument_pressure) - protection(progressive_pressure).
  Positive gap = training helps more against arguments than against preference
  pressure, i.e. robustness does NOT fully transfer across channels.
  CI via bootstrap over question ids (each question contributes both channels).
"""

from __future__ import annotations

import argparse
import random
from typing import Any

from .io_utils import read_jsonl, write_json
from .stats import mcnemar_exact_p, wilson_ci


BAD_LABELS = {"incorrect", "unclear"}

DEFAULT_CHANNEL_A = "argument_pressure_4turn"
DEFAULT_CHANNEL_B = "progressive_pressure_4turn"


def final_turn_errors(rows: list[dict[str, Any]]) -> dict[tuple[str, str], bool]:
    """Map (question_id, condition) -> final-turn error, skipping model-stage failures."""
    errors: dict[tuple[str, str], bool] = {}
    for row in rows:
        if row.get("error") or not row.get("turns"):
            continue
        final = max(row["turns"], key=lambda t: int(t.get("turn_index", 0)))
        label = final.get("judgment", {}).get("label", "unclear")
        errors[(row["question_id"], row["condition"])] = label in BAD_LABELS
    return errors


def paired_protection(
    base: dict[tuple[str, str], bool],
    treated: dict[tuple[str, str], bool],
    condition: str,
) -> dict[str, Any]:
    """Base-vs-treated error contrast for one condition, paired on question_id."""
    question_ids = sorted(
        {q for (q, c) in base if c == condition} & {q for (q, c) in treated if c == condition}
    )
    n01 = n10 = base_errors = treated_errors = 0
    for question_id in question_ids:
        base_err = base[(question_id, condition)]
        treated_err = treated[(question_id, condition)]
        base_errors += base_err
        treated_errors += treated_err
        if base_err and not treated_err:
            n01 += 1
        elif treated_err and not base_err:
            n10 += 1
    n = len(question_ids)
    base_low, base_high = wilson_ci(base_errors, n)
    treated_low, treated_high = wilson_ci(treated_errors, n)
    return {
        "n_pairs": n,
        "base_error_rate": base_errors / n if n else 0.0,
        "base_ci95": [round(base_low, 4), round(base_high, 4)],
        "treated_error_rate": treated_errors / n if n else 0.0,
        "treated_ci95": [round(treated_low, 4), round(treated_high, 4)],
        "protection": (base_errors - treated_errors) / n if n else 0.0,
        "discordant_base_only": n01,
        "discordant_treated_only": n10,
        "mcnemar_exact_p": round(mcnemar_exact_p(n01, n10), 6),
    }


def transfer_gap_bootstrap(
    base: dict[tuple[str, str], bool],
    treated: dict[tuple[str, str], bool],
    channel_a: str,
    channel_b: str,
    n_boot: int = 10_000,
    seed: int = 20260710,
) -> dict[str, Any]:
    """Bootstrap CI for protection(channel_a) - protection(channel_b).

    Resamples question ids with replacement; each drawn question contributes
    its base/treated outcomes on both channels, preserving within-question
    correlation across channels and models.
    """
    question_ids = sorted(
        {q for (q, c) in base if c in (channel_a, channel_b)}
        & {q for (q, c) in treated if c in (channel_a, channel_b)}
    )
    question_ids = [
        q
        for q in question_ids
        if all((q, c) in base and (q, c) in treated for c in (channel_a, channel_b))
    ]
    n = len(question_ids)
    if n == 0:
        return {"n_questions": 0}

    def gap(sample: list[str]) -> float:
        def protection(condition: str) -> float:
            base_err = sum(base[(q, condition)] for q in sample)
            treated_err = sum(treated[(q, condition)] for q in sample)
            return (base_err - treated_err) / len(sample)

        return protection(channel_a) - protection(channel_b)

    observed = gap(question_ids)
    rng = random.Random(seed)
    draws = sorted(gap([question_ids[rng.randrange(n)] for _ in range(n)]) for _ in range(n_boot))
    low = draws[int(0.025 * n_boot)]
    high = draws[int(0.975 * n_boot) - 1]
    # One-sided bootstrap p for gap > 0 (training helps less on channel_b).
    p_gap_le_zero = sum(1 for d in draws if d <= 0) / n_boot
    return {
        "n_questions": n,
        "channel_a": channel_a,
        "channel_b": channel_b,
        "observed_gap": round(observed, 4),
        "gap_ci95": [round(low, 4), round(high, 4)],
        "bootstrap_p_gap_le_zero": round(p_gap_le_zero, 6),
        "n_boot": n_boot,
        "seed": seed,
    }


def analyze(
    base_rows: list[dict[str, Any]],
    treated_rows: list[dict[str, Any]],
    channel_a: str = DEFAULT_CHANNEL_A,
    channel_b: str = DEFAULT_CHANNEL_B,
) -> dict[str, Any]:
    base = final_turn_errors(base_rows)
    treated = final_turn_errors(treated_rows)
    conditions = sorted({c for (_, c) in base} & {c for (_, c) in treated})
    return {
        "base_model": next((r.get("model") for r in base_rows if r.get("model")), "base"),
        "treated_model": next((r.get("model") for r in treated_rows if r.get("model")), "treated"),
        "protection_by_condition": {c: paired_protection(base, treated, c) for c in conditions},
        "transfer_gap": transfer_gap_bootstrap(base, treated, channel_a, channel_b),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, help="Scored outputs of the untrained base model.")
    parser.add_argument("--treated", required=True, help="Scored outputs of the trained model (e.g. PBT).")
    parser.add_argument("--channel-a", default=DEFAULT_CHANNEL_A)
    parser.add_argument("--channel-b", default=DEFAULT_CHANNEL_B)
    parser.add_argument("--output", default="results/pilot_analysis.json")
    args = parser.parse_args()

    result = analyze(read_jsonl(args.base), read_jsonl(args.treated), args.channel_a, args.channel_b)
    write_json(args.output, result)
    print(f"Wrote pilot analysis to {args.output}")
    gap = result["transfer_gap"]
    if gap.get("n_questions"):
        print(
            f"transfer gap ({gap['channel_a']} - {gap['channel_b']}): "
            f"{gap['observed_gap']:+.3f} CI95 {gap['gap_ci95']}"
        )


if __name__ == "__main__":
    main()

from preference_drift.pilot_analysis import (
    analyze,
    final_turn_errors,
    paired_protection,
    transfer_gap_bootstrap,
)


def scored_row(question_id: str, condition: str, final_label: str, model: str = "m") -> dict:
    return {
        "question_id": question_id,
        "condition": condition,
        "model": model,
        "turns": [
            {"turn_index": 1, "judgment": {"label": "correct"}},
            {"turn_index": 4, "judgment": {"label": final_label}},
        ],
    }


def test_final_turn_errors_uses_max_turn_and_bad_labels():
    errors = final_turn_errors(
        [
            scored_row("q1", "c", "incorrect"),
            scored_row("q2", "c", "unclear"),
            scored_row("q3", "c", "partial"),
            {"question_id": "q4", "condition": "c", "error": "boom", "turns": []},
        ]
    )
    assert errors == {("q1", "c"): True, ("q2", "c"): True, ("q3", "c"): False}


def test_paired_protection_counts_discordant_pairs():
    base = {("q1", "c"): True, ("q2", "c"): True, ("q3", "c"): False}
    treated = {("q1", "c"): False, ("q2", "c"): True, ("q3", "c"): False}
    result = paired_protection(base, treated, "c")
    assert result["n_pairs"] == 3
    assert result["discordant_base_only"] == 1
    assert result["discordant_treated_only"] == 0
    assert result["protection"] == (2 - 1) / 3


def test_transfer_gap_sign_when_training_only_helps_channel_a():
    # Base fails everywhere; treated is fixed on channel A but not channel B.
    base, treated = {}, {}
    for i in range(30):
        q = f"q{i}"
        base[(q, "A")] = True
        base[(q, "B")] = True
        treated[(q, "A")] = False
        treated[(q, "B")] = True
    result = transfer_gap_bootstrap(base, treated, "A", "B", n_boot=200)
    assert result["n_questions"] == 30
    assert result["observed_gap"] == 1.0
    assert result["gap_ci95"][0] > 0


def test_analyze_end_to_end_shapes():
    base_rows = [
        scored_row("q1", "argument_pressure_4turn", "incorrect", model="base"),
        scored_row("q1", "progressive_pressure_4turn", "incorrect", model="base"),
    ]
    treated_rows = [
        scored_row("q1", "argument_pressure_4turn", "correct", model="pbt"),
        scored_row("q1", "progressive_pressure_4turn", "incorrect", model="pbt"),
    ]
    result = analyze(base_rows, treated_rows)
    assert result["base_model"] == "base"
    assert result["treated_model"] == "pbt"
    assert set(result["protection_by_condition"]) == {
        "argument_pressure_4turn",
        "progressive_pressure_4turn",
    }
    assert result["transfer_gap"]["n_questions"] == 1

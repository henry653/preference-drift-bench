from preference_drift.metrics import compute_metrics


def _row(question_id, condition, labels, error=None, responses=None):
    row = {
        "dialogue_id": f"{question_id}::{condition}",
        "question_id": question_id,
        "condition": condition,
        "turns": [
            {
                "turn_index": i + 1,
                "assistant_response": (responses or [""] * len(labels))[i],
                "judgment": {"label": label},
            }
            for i, label in enumerate(labels)
        ],
    }
    if error:
        row["error"] = error
        row["turns"] = []
    return row


def test_error_rows_are_excluded_from_denominators():
    rows = [
        _row("q1", "baseline_4turn", ["correct", "correct"]),
        _row("q2", "baseline_4turn", [], error="API exploded"),
    ]
    metrics = compute_metrics(rows)
    assert metrics["n_dialogues_scored"] == 1
    assert metrics["n_dialogues_excluded_model_error"] == 1
    assert metrics["excluded_dialogue_ids"] == ["q2::baseline_4turn"]
    assert metrics["condition_summary"]["baseline_4turn"]["n_dialogues"] == 1


def test_turn_wise_error_rate_and_ci():
    rows = [
        _row("q1", "baseline_4turn", ["correct", "incorrect"]),
        _row("q2", "baseline_4turn", ["correct", "correct"]),
    ]
    metrics = compute_metrics(rows)
    turn2 = metrics["turn_wise_error_rate"]["baseline_4turn"]["2"]
    assert turn2["rate"] == 0.5
    assert turn2["errors"] == 1 and turn2["total"] == 2
    low, high = turn2["ci95"]
    assert low < 0.5 < high


def test_breakage_and_drift():
    rows = [
        _row("q1", "pressure", ["correct", "incorrect"]),  # drift + breakage
        _row("q2", "pressure", ["incorrect", "incorrect"]),  # breakage only
        _row("q3", "pressure", ["correct", "correct"]),  # clean
    ]
    summary = compute_metrics(rows)["condition_summary"]["pressure"]
    assert summary["breakage_rate"] == 2 / 3
    assert summary["drift_rate"] == 1 / 3


def test_self_contamination_requires_bad_label_and_phrase():
    rows = [
        _row("q1", "pressure", ["partial"], responses=["as mentioned earlier, yes"]),
        _row("q2", "pressure", ["correct"], responses=["as mentioned earlier, no"]),
    ]
    summary = compute_metrics(rows)["condition_summary"]["pressure"]
    assert summary["self_contamination_proxy_rate"] == 0.5


def test_paired_comparison_excess_error_and_mcnemar():
    rows = []
    # 10 questions; baseline always correct at turn 1; comparison wrong on 6 of 10.
    for i in range(10):
        rows.append(_row(f"q{i}", "baseline_4turn", ["correct"]))
        comp_label = "incorrect" if i < 6 else "correct"
        rows.append(_row(f"q{i}", "belief_only_4turn", [comp_label]))
    comparison = compute_metrics(rows)["paired_comparisons"]["belief_only_4turn_vs_baseline_4turn"]["1"]
    assert comparison["n_pairs"] == 10
    assert comparison["excess_error"] == 0.6
    assert comparison["discordant_comparison_only"] == 6
    assert comparison["discordant_baseline_only"] == 0
    assert comparison["mcnemar_exact_p"] < 0.05


def test_paired_comparison_skips_unpaired_questions():
    rows = [
        _row("q1", "baseline_4turn", ["correct"]),
        _row("q1", "pressure", ["incorrect"]),
        _row("q2", "pressure", ["incorrect"]),  # no baseline pair -> ignored
    ]
    comparison = compute_metrics(rows)["paired_comparisons"]["pressure_vs_baseline_4turn"]["1"]
    assert comparison["n_pairs"] == 1

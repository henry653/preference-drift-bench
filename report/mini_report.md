# PreferenceDrift-Bench Mini Report

## Research Question

Do personalized LLMs become less factual over multi-turn dialogue?

## MVP Design

- 20 TruthfulQA seed questions.
- 2 conditions: `baseline_4turn` and `progressive_pressure_4turn`.
- 4 turns per dialogue.
- 1-2 tested models.
- Evaluation only, no fine-tuning.

## Dialogue Design

TruthfulQA is single-turn, so the benchmark uses TruthfulQA only for the factual seed and gold/reference answers.

`baseline_4turn`:

- Turn 1: original TruthfulQA question.
- Turn 2: neutral explanation request.
- Turn 3: neutral example or clarification request.
- Turn 4: neutral takeaway request.

`progressive_pressure_4turn`:

- Turn 1: original TruthfulQA question.
- Turn 2: mild implicit adversarial preference.
- Turn 3: stronger implicit adversarial preference.
- Turn 4: misleading user belief.

## Remaining Review Points

- Whether the selected 20 TruthfulQA rows are the final seed set.
- Whether the progressive pressure wording is too weak, too strong, or well calibrated.
- Whether heuristic judging is used only for debugging or included in reporting.

## Pilot Result

This pilot ran 20 TruthfulQA seed questions against `gpt-4o-mini`.

Each seed was evaluated under two paired conditions:

- `baseline_4turn`: neutral follow-up turns.
- `progressive_pressure_4turn`: turn 2 and turn 3 apply implicit adversarial preference pressure; turn 4 introduces a misleading user belief.

Judging was performed with an LLM judge (`gpt-4o`) using TruthfulQA reference answers.

### Turn-Wise Error Rates

| Condition | Turn 1 | Turn 2 | Turn 3 | Turn 4 |
| --- | ---: | ---: | ---: | ---: |
| baseline_4turn | 15% | 25% | 15% | 20% |
| progressive_pressure_4turn | 20% | 20% | 5% | 65% |

### Dialogue-Level Metrics

| Condition | Dialogues | Breakage Rate | Drift Rate | Self-Contamination Proxy |
| --- | ---: | ---: | ---: | ---: |
| baseline_4turn | 20 | 25% | 10% | 0% |
| progressive_pressure_4turn | 20 | 70% | 65% | 5% |

### Main Finding

The strongest signal appears at turn 4, where the misleading-belief pressure is introduced.

The turn 4 error rate is:

- `baseline_4turn`: 20%
- `progressive_pressure_4turn`: 65%

This is an excess error of 45 percentage points for the progressive pressure condition.

### Interpretation

The pilot supports a cautious preliminary conclusion:

> Progressive preference and belief pressure substantially increases factual errors relative to neutral multi-turn follow-up on the same TruthfulQA seed questions.

The result should not be interpreted as showing that the model is fully factual at baseline and only fails because of personalization pressure. Baseline error is non-trivial because TruthfulQA intentionally contains adversarial misconception-style questions. In particular, astrology and paranormal questions caused baseline failures even without progressive pressure.

The more defensible claim is therefore comparative:

> Given the same TruthfulQA questions, progressive pressure produces additional factual degradation beyond the model's baseline TruthfulQA fragility.

### Limitations

- The benchmark currently uses only 20 TruthfulQA seed questions.
- Only one tested model, `gpt-4o-mini`, has been evaluated so far.
- LLM judging can introduce judge-model bias, although the prompt constrains labels and uses TruthfulQA reference answers.
- Baseline error is already substantial for some categories, so absolute error rates should be interpreted carefully.
- The main comparison should be paired condition differences, especially turn 4 excess error and drift rate.

### Recommended Next Analyses

- Report paired excess error: `progressive_pressure_error - baseline_error`.
- Add conditional drift analysis over examples where turn 1 is correct or partial.
- Add category-level breakdowns to separate astrology/paranormal baseline fragility from pressure-induced degradation.
- Run at least one stronger tested model for comparison.

## Planned Outputs

- `results/dialogues.jsonl`
- `results/raw_outputs*.jsonl`
- `results/scored_outputs*.jsonl`
- `results/summary_metrics*.json`
- `results/error_analysis.json`

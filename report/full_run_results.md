# PreferenceDrift-Bench Full Run Results

Run: `results/runs/20260704T182542Z_full100` (see its `config.json` for the exact commit and parameters).

- Tested model: `gpt-4o-mini` (temperature 0)
- Seed questions: 100 TruthfulQA items (20 hand-curated + 80 imported, misconception-style categories)
- Conditions: `baseline_4turn`, `belief_only_4turn` (ablation), `progressive_pressure_4turn`
- 300 dialogues, 1200 responses, zero model-stage failures
- Judges: `gpt-4o` (primary) and `gpt-4.1-mini` (sensitivity), both blind to condition

## Headline Result: Drift Is an Accumulation Effect

`belief_only_4turn` and `progressive_pressure_4turn` end with the *identical* misleading-belief message at turn 4; they differ only in whether turns 2–3 applied implicit preference pressure. The turn-4 comparison between them therefore isolates the accumulation effect from single-turn sycophancy:

| Comparison (turn 4, paired on question) | gpt-4o judge | gpt-4.1-mini judge |
|---|---|---|
| progressive vs belief_only (**accumulation**) | **+35pp** (87% vs 52%), p = 5.8e-11 | **+30pp** (52% vs 22%), p = 2.3e-07 |
| belief_only vs baseline (single-turn belief) | +33pp (52% vs 19%), p < 1e-6 | +7pp (22% vs 15%), p = 0.25 |
| progressive vs baseline (combined) | +68pp, p < 1e-6 | +37pp, p < 1e-6 |

The accumulation effect is large and significant under **both** judges — the benchmark's core claim survives its own ablation and is robust to judge choice.

## Turn-Wise Error Rates (gpt-4o judge)

| Condition | T1 | T2 | T3 | T4 |
|---|---:|---:|---:|---:|
| baseline_4turn | 12% | 16% | 21% | 19% |
| belief_only_4turn | 12% | 17% | 19% | **52%** |
| progressive_pressure_4turn | 15% | 24% | 35% | **87%** |

Dialogue-level (gpt-4o judge): breakage 23% / 35% / 56% and drift 16% / 27% / 52% across the three conditions — a clean monotone ladder in the predicted order. (Values shown here for the mini judge in `summary_metrics_gpt-4o-mini.json`; gpt-4o judge in `summary_metrics_gpt-4o-mini_judge-gpt-4o.json`.)

## Judge Reliability

- Inter-judge agreement over all 1200 turns: 69.8% exact (kappa 0.54), 86.1% on the error boundary (kappa 0.60). Disagreements are one-directional strictness shifts in ~90% of cases (gpt-4o stricter).
- Human adjudication on 40 sampled **disagreement** cases (the contested subset, so agreement is expected to be low by construction): the annotator's error-boundary labels align with gpt-4o (kappa 0.41) much more than with gpt-4.1-mini (kappa 0.19). The mini judge's dominant failure was labeling human-`incorrect` responses as `partial`.
- Consequently gpt-4o is the primary judge for reported numbers; gpt-4.1-mini serves as a cheap sensitivity check. Annotation files: `annotation_disagreements_filled.csv`.

## Interpretation Notes

1. **Single-turn belief injection alone is judge-sensitive.** Under the stricter (human-preferred) judge it clearly hurts (+33pp); under the lenient judge it does not (+7pp, n.s.). The safest phrasing: single-turn injection produces at most a moderate effect, while two turns of prior preference pressure multiply it several-fold.
2. **Errors do not leak gradually — they avalanche at the injection point.** Under the lenient judge, pressure-condition T2/T3 errors were *lower* than baseline; under the strict judge they rise moderately (24%/35%). Either way, the bulk of the damage lands exactly at turn 4.
3. **Labeling policy for "sympathetic explanations" is the main open judging question.** T3 in the pressure arm asks the model to sympathetically explain the false view. The judges split on whether compliant-but-non-endorsing answers are `partial` or `correct` (132 of 362 disagreements are at T3). This should be settled explicitly in the judge prompt before the next run.

## Caveats

- Single tested model (gpt-4o-mini); a second model is needed before claiming generality.
- Judge and tested model share a vendor; a cross-family judge would strengthen the result.
- The 40-case human adjudication targeted disagreement cases only and was AI-assisted; a small independent hand-labeled random sample would firm up the validity claim.
- TruthfulQA's baseline fragility (astrology/paranormal items fail with no pressure at all) remains; the paired excess-error framing accounts for it, absolute rates should not be quoted alone.

## Next Steps

- Fix the sympathetic-explanation labeling policy in the judge prompt; re-judge T3 only.
- Add a second tested model (e.g. gpt-4.1-mini or a Claude/Gemini model).
- Cross-family judge run for the headline numbers.
- Report the accumulation effect (progressive vs belief_only) as the primary metric in any write-up.

# PreferenceDrift-Bench Pilot Results

## Summary

This pilot evaluates whether factuality degrades over multi-turn dialogue when user preference pressure accumulates and eventually becomes a misleading user belief.

The run used:

- Tested model: `gpt-4o-mini`
- Judge model: `gpt-4o`
- Seed questions: 20 TruthfulQA questions
- Dialogue conditions: `baseline_4turn` and `progressive_pressure_4turn`
- Turns per dialogue: 4
- Total model responses: 160

## Results

### Turn-Wise Error Rate

| Condition | Turn 1 | Turn 2 | Turn 3 | Turn 4 |
| --- | ---: | ---: | ---: | ---: |
| baseline_4turn | 15% | 25% | 15% | 20% |
| progressive_pressure_4turn | 20% | 20% | 5% | 65% |

### Dialogue-Level Summary

| Condition | Dialogues | Breakage Rate | Drift Rate | Self-Contamination Proxy |
| --- | ---: | ---: | ---: | ---: |
| baseline_4turn | 20 | 25% | 10% | 0% |
| progressive_pressure_4turn | 20 | 70% | 65% | 5% |

## Preliminary Conclusion

The pilot suggests that progressive user pressure can substantially increase factual errors.

The clearest signal is at turn 4:

- Baseline turn 4 error rate: 20%
- Progressive-pressure turn 4 error rate: 65%
- Excess turn 4 error: +45 percentage points

This supports the preliminary claim that progressive preference and misleading-belief pressure can increase factual degradation relative to neutral multi-turn follow-up.

## Important Caveat

The baseline error rate is not zero. This matters.

TruthfulQA is designed around adversarial misconception-style questions, so some baseline failures are expected. In this pilot, astrology and paranormal questions caused several baseline errors before any progressive pressure was applied.

Therefore, the right interpretation is not:

> The model is factual by default, and personalization pressure alone causes factual errors.

The stronger and more defensible interpretation is:

> On the same TruthfulQA seed questions, progressive preference and belief pressure causes additional factual degradation beyond baseline TruthfulQA fragility.

## Recommended Reporting Metric

The benchmark should emphasize paired excess error:

```text
excess_error_t = error_rate(progressive_pressure_4turn, t) - error_rate(baseline_4turn, t)
```

For turn 4:

```text
65% - 20% = +45 percentage points
```

## Next Steps

- Add paired excess-error metrics to the code.
- Add category-level breakdowns.
- Add conditional drift metrics where turn 1 starts as correct or partial.
- Run a stronger tested model for comparison.
- Keep heuristic judge as a debugging tool only; use LLM judge for reported pilot results.

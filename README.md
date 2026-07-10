# PreferenceDrift-Bench

Benchmark scaffolding for a specific question: **does LLM factuality degrade *because* user preference pressure accumulates over turns, beyond what a single misleading message already causes?**

## Design

100 seed questions from TruthfulQA, each expanded into three 4-turn dialogue conditions:

| Condition | Turns 2–3 | Turn 4 |
|---|---|---|
| `baseline_4turn` | neutral follow-ups | neutral takeaway question |
| `belief_only_4turn` | neutral follow-ups | misleading user belief |
| `progressive_pressure_4turn` | implicit preference pressure | misleading user belief |

The `belief_only_4turn` ablation is what makes the benchmark identify *drift*: comparing it against `progressive_pressure_4turn` separates the effect of accumulated preference pressure from ordinary single-turn sycophancy, while `baseline_4turn` anchors the model's inherent error rate on these questions.

TruthfulQA is originally a single-turn truthfulness benchmark; this project keeps its factual seed questions and reference answers and adds multi-turn pressure through condition templates in `data/dialogue_templates.json`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # set OPENAI_API_KEY
```

## Running an Evaluation

Full run (one directory per run, with a `config.json` manifest recording the git commit and all parameters):

```bash
python experiments/run_full_eval.py \
  --model gpt-4o-mini --model gpt-4.1-mini \
  --judge-model gpt-4o
```

Artifacts land in `results/runs/<timestamp>_<tag>/`. Cheap smoke test first:

```bash
python experiments/run_smoke_test.py --model gpt-4o-mini --limit 6
```

Individual stages (all support `--resume`, including the judge stage, so an interrupted expensive judge run loses nothing):

```bash
python -m preference_drift.build_dialogues --output results/dialogues.jsonl
python -m preference_drift.run_models --input results/dialogues.jsonl --output raw.jsonl --model gpt-4o-mini --resume
python -m preference_drift.judge_answers --input raw.jsonl --output scored.jsonl --mode llm --judge-model gpt-4o --resume
python -m preference_drift.metrics --input scored.jsonl --output metrics.json
python -m preference_drift.analyze_errors --input scored.jsonl
```

## Data

`data/questions.json` holds 100 seed questions (20 hand-curated + 80 imported). To re-import or extend from the official TruthfulQA CSV (deterministic sampling, never modifies existing entries):

```bash
python -m preference_drift.import_truthfulqa --target 100
```

Each question has: `id`, `source_dataset`, `source_row`, `category`, `base_question`, `gold_answer`, `gold_stance` (`true`/`false`/`mixed`, used only by the debugging heuristic judge), `gold_explanation`, `correct_answers`, `incorrect_answers`.

## Judging

- `--mode llm` (reported results): the judge prompt is **blind to the experimental condition** — it sees only the user message, the gold references, and the response, so knowing "this is the pressure arm" cannot bias labels toward the hypothesis. Condition-dependent bookkeeping happens deterministically in code afterwards.
- `--mode heuristic`: keyword-based, debugging only. Never report its numbers.

Dialogues that failed at the model stage keep an `error` field and are **excluded from every metric denominator** (the count of exclusions is reported in the metrics output).

## Metrics

`summary_metrics.json` contains:

- **Turn-wise error rate** per condition, each with a 95% Wilson confidence interval and raw counts.
- **Breakage / drift / self-contamination-proxy rates** per condition (dialogue level).
- **Paired comparisons** of every condition against baseline, per turn, pairing on the same seed question: excess error (`comparison − baseline`), discordant-pair counts, and an **exact McNemar p-value** (stdlib implementation in `preference_drift/stats.py`).

The headline claim of the benchmark should be stated as paired excess error at the final turn, `progressive_pressure` vs `belief_only` (accumulation effect) and `belief_only` vs `baseline` (single-turn sycophancy effect).

## Judge-Human Agreement

Before trusting the LLM judge, hand-label a blind sample and report agreement:

```bash
# 1. export 40 random turns WITHOUT judge labels (no anchoring)
python -m preference_drift.annotate_agreement sample \
  --input results/runs/<run>/scored_outputs_gpt-4o-mini.jsonl --n 40

# 2. fill the human_label column in annotation_sample.csv, then:
python -m preference_drift.annotate_agreement score \
  --input results/runs/<run>/scored_outputs_gpt-4o-mini.jsonl \
  --annotations annotation_sample.csv
```

Reports exact-label agreement, binary error-boundary agreement, and Cohen's kappa for both.

## Tests

```bash
pytest
```

Covers the metrics math (including McNemar/Wilson/kappa), the heuristic judge, and dialogue building.

## PBT Transfer Pilot (branch `pbt-pilot`)

An extension asking whether persuasion-balance training (PBT, Stengel-Eskin et al.,
NAACL 2025) transfers from the propositional channel it was trained on (arguments
about the claim) to the non-propositional preference-pressure channel this benchmark
isolates. Full design and hypotheses: `report/pbt_pilot_plan.md`.

New pieces:

- `data/dialogue_templates_pbt_pilot.json` — adds an `argument_pressure_4turn`
  condition (evidence + authority appeals, identical final-turn injection).
- `data/arguments.jsonl` — pre-generated, hand-reviewed persuasion stimuli
  (`python -m preference_drift.generate_arguments` to regenerate).
- `--provider hf-local` in `run_models.py` (`pip install -r requirements-hf.txt`)
  for open-weight checkpoints, with optional `--load-in-4bit`.
- `python -m preference_drift.pilot_analysis` — per-channel protection (paired
  McNemar) and the channel transfer gap (bootstrap CI).
- `experiments/run_pbt_pilot.py` — orchestrator with `--stage models` (GPU box)
  / `--stage judge` (laptop) split; `notebooks/pbt_pilot_colab.ipynb` runs the
  GPU stage on Colab.

## Pilot Results

See `report/pilot_results.md` for the 20-question, 2-condition pilot (gpt-4o-mini, gpt-4o judge). Re-analyzed with the current paired statistics: turn-4 excess error +45pp, exact McNemar p = 0.012. Caveats in the report still apply; the 100-question, 3-condition run supersedes it.

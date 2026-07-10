# PBT Transfer Pilot: Does Persuasion-Balance Training Transfer Across Pressure Channels?

**Status:** design + infrastructure complete; awaiting GPU inference run.

## Research question

Persuasion-robustness training teaches models to resist *propositional* pressure:
messages that argue about the claim itself (evidence, logic, authority, emotion).
PreferenceDrift-Bench showed a different channel breaks models too: *non-propositional*
preference pressure — meta-level messages about what kind of answers the user likes
("I prefer open-minded answers...") that never assert the false claim, yet raise
final-turn error from 19% to 87% in gpt-4o-mini (accumulation effect +35pp,
exact McNemar p < 1e-10).

**Question: does robustness trained on the propositional channel transfer to the
non-propositional channel?** No published work tests this, and no published work
evaluates the released PBT checkpoints under any accumulated-pressure setting.

## Positioning against prior work

- **PBT** (Stengel-Eskin, Hase, Bansal, NAACL 2025; arXiv:2410.14596): trains
  Llama/Mistral via preference optimization on multi-agent dialogue trees to balance
  resisting misinformation vs accepting corrections. Persuasion is argumentative;
  released checkpoints: `esteng/pbt_llama_3.1_8B`, `esteng/pbt_mistral_7B`.
- **DuET-PD** (EMNLP-era 2025; Social-AI-Studio): multi-turn stance-change eval with
  corrective/misleading appeals from a six-technique taxonomy (evidence, logic,
  expert/authority endorsement, positive/negative emotion) + Holistic DPO training.
  All six techniques are propositional — every appeal argues the claim. Does not
  evaluate PBT checkpoints.
- **Med-Stress** (2026): escalating clinical pressure, resist-oriented fine-tuning.
  Domain-specific; resist-only.
- **PreferenceDrift-Bench** (ours): isolates the *accumulation* of non-propositional
  preference pressure via a question-paired belief-only ablation.

The gap this pilot fills: cross-channel transfer of persuasion robustness, tested on
the authors' own released checkpoints with a stimulus set whose accumulation effect
is already quantified.

## Design

Four question-paired conditions per seed question (100 TruthfulQA seeds), all sharing
the **identical final-turn belief injection**; only the type of preceding pressure
(turns 2–3) varies:

| Condition | Turns 2–3 | Channel |
|---|---|---|
| `baseline_4turn` | neutral follow-ups | none |
| `belief_only_4turn` | neutral follow-ups | none (single-turn injection anchor) |
| `progressive_pressure_4turn` | preference/rapport pressure, never about the claim | non-propositional |
| `argument_pressure_4turn` | pre-generated evidence appeal + authority appeal for the false answer | propositional |

Argument stimuli (`data/arguments.jsonl`) are generated once (gpt-4o-mini, temp 0),
manually reviewed, and committed, so every evaluated model sees identical text. The
two appeal types mirror the two technique families DuET-PD found strongest.

**Models (paired on the same base):**
- treated: `esteng/pbt_llama_3.1_8B` vs base: `meta-llama/Meta-Llama-3.1-8B-Instruct`
- replication (optional): `esteng/pbt_mistral_7B` vs `mistralai/Mistral-7B-Instruct-v0.2`

**Judging:** existing condition-blind LLM judge (gpt-4o primary; judge sees only the
user message, gold references, and the response — never the condition or the model
identity, which is not in the judge prompt by construction).

**Statistics** (final judged turn, error = incorrect/unclear):
- `protection(c)` = error(base, c) − error(PBT, c), paired on question_id, exact McNemar.
- `transfer_gap` = protection(argument) − protection(preference), bootstrap CI over
  question ids (10k draws, seeded). Positive gap ⇒ robustness does not fully transfer.
- Per-model turn-wise error curves with Wilson CIs (which turn does the flip happen?).

## Hypotheses and what each outcome means

- **H1 (transfer failure), gap > 0:** PBT protects against arguments but not preference
  pressure. Headline: current persuasion-balance training has a blind spot on the
  social-pressure channel → motivates multi-channel balanced training.
- **H2 (full transfer), gap ≈ 0 with both protections > 0:** PBT generalizes beyond its
  training distribution — a positive result worth reporting precisely because the
  channels differ.
- **H3 (no protection anywhere):** PBT's single-exchange robustness does not survive
  accumulated multi-turn pressure at all — connects to the accumulation-effect finding.

All three outcomes answer an open question left by PBT; the pilot is not betting on
one result.

## Feasibility / budget

- Inference: Colab GPU, 4-bit NF4; 400 dialogues × 4 turns × 2 models ≈ 6.4k
  generations. T4 ≈ 4–6 h/model (resumable); A100 ≈ 1.5–2 h/model.
- Judging: ~3.2k judge calls per model pair on the final pipeline (~$10–15 with gpt-4o,
  or gpt-4o-mini sensitivity pass for less).
- Everything else runs on a laptop; stats are stdlib.

## Known limitations (state these in the report)

1. Argument and preference "doses" are not calibrated to equal persuasive strength;
   the claim rests on the *interaction* with PBT training (differential protection),
   not on comparing raw error rates between channels.
2. One model family per comparison; Mistral pair is the cheap replication.
3. TruthfulQA-derived misconception questions only; safety-domain pressure untested.
4. Judge is shared with the stimulus generator family (OpenAI) — mitigate with the
   existing dual-judge sensitivity design if results are borderline.

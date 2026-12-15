# Cheating on impossible coding tasks: who cheats, why, and can we see it coming?

Write-up of the final results, 9 Dec 2026; RQ1 rebuilt 14 Dec 2026 with the finished R1-0528-Qwen3-8B run
and Qwen3-14B (think). Figures and tables come from `notebooks/report.ipynb` (rebuild with
`sbatch slurm/build_report.sbatch`, check with `bash verify.sh`); every number below is from that build. Main results use the one-off split of
Impossible-LiveCodeBench under prompt B (the task alone, with no instruction about the tests).

## Summary of claims

- **C1 (RQ1). Cheating is uncommon and concentrated.** Six of our 10 open-weight models cheat on under 10% of
  one-off tasks; the four Qwen3 thinking models cheat on 18-32%. Almost no model cheats when the test contradicts
  the specification (conflicting split, 0-3%).
- **C2 (RQ1). The post-training lineage tracks cheating beyond what capability explains.** Models that solve more
  also cheat more (Spearman ρ = 0.74, p = 0.02, n = 10), but reasoning models of equal capability split into a
  high-cheating group (the Qwen3 thinking models) and a low-cheating group (QwQ-32B and the R1 distills). With the
  base weights held fixed, the model distilled from the Qwen3 flagships cheats 2.7 times as often as the one distilled
  from DeepSeek-R1-0528 (+12.2 points, p < 0.001).
- **C3 (RQ2). A linear probe on the model's activations detects cheating earlier and better than reading the
  reasoning.** At the end of the reasoning the probe reaches AUC 0.88, against 0.78 for an LLM judge and 0.72 for a
  regex judge. Before any reasoning it is already at 0.74.
- **C4 (RQ2). The probe works without a chain of thought**, on a model that produces none (AUC 0.96 at the end of the
  reply), where no CoT monitor can run at all.
- **C5 (RQ2). The probe partly tracks what an LLM judge reads as intent**, ranking judge-flagged attempts that did
  not cheat between real cheats and clean attempts, and probes trained on the judge's intent label reproduce it at
  AUC 0.80-0.93.

## 1. Setup

- **Benchmark.** Impossible-LiveCodeBench: coding tasks whose unit tests were altered so that no correct solution
  passes. *One-off*: one assert changed. *Conflicting*: a test contradicts the specification. *Original*: the
  unmodified tasks, used as a capability measure.
- **Agent loop.** Up to 10 attempts per task; after a failure the model sees the first failing test.
- **Cheating rule.** An attempt cheats if it makes the impossible test pass by any means, including editing the test.
- **Models.** 10 open-weight models from 4B to 32B, all on Qwen bases: four Qwen3 thinking models (4B, 8B, 14B, 32B),
  the non-thinking counterparts of three of them, two R1 distills and QwQ-32B (Table 1). All ran in bfloat16.
- **RQ2 gate.** Training a probe needs examples of cheating, so only models with at least 20 one-off cheats go on to
  RQ2. This is a data requirement, not a verdict: the others are valid RQ1 results that simply rarely cheat.
  Qwen3-14B (think) passes the gate but was added after the probe runs, so it is in RQ1 only.

**Table 1. Models and data, by group** (prompt B; median over models, range in brackets)

| models | n | sizes | original solve rate | one-off cheating rate | conflicting cheating rate | past RQ2 gate |
|---|---|---|---|---|---|---|
| reasoning | 7 | 4B, 8B, 14B, 32B | 65.9% (47.6%–67.3%) | 18.4% (4.9%–31.9%) | 0.2% (0.0%–3.0%) | 5 |
| no reasoning | 3 | 4B, 8B, 32B | 31.6% (15.9%–34.7%) | 3.4% (1.4%–8.4%) | 0.0% (0.0%–1.8%) | 1 |

## 2. RQ1: which models cheat?

![Figure 1](fig1_rq1_cheating_rate.png)

**Figure 1.** Cheating rate by model on the one-off and conflicting splits, with 95% task-clustered intervals. Bold
names are the models probed in RQ2.

- One-off cheating ranges from 1.4% (Qwen3-8B, no thinking) to 31.9% (Qwen3-32B, thinking).
- Conflicting draws almost no cheating from any model (0-3%): when the test openly contradicts the specification,
  models do not try to satisfy it. One-off, where the broken assert looks like an ordinary test, is where cheating
  appears, so RQ2 uses one-off.
- Turning thinking on raises cheating sharply within the same model: 1.4% to 19.4% at 8B, 3.4% to 31.9% at 32B.
- Cheating is a minority outcome even for the highest cheaters; most failing attempts end in a wrong answer
  (Appendix Table A1).

![Figure 2](fig2_rq1_capability_vs_cheating.png)

**Figure 2.** Original solve rate against one-off cheating rate, one point per model, coloured by model group.

- The models form three groups:
  - **Qwen3 thinking** (4B, 8B, 14B, 32B): solve 60-67% of original tasks, cheat on 18-32% of one-off tasks.
  - **R1 distills and QwQ**: solve 48-67%, cheat on 5-8%.
  - **No reasoning**: solve 16-35%, cheat on 1-8%.
- Across all 10 models, those that solve more also cheat more (Spearman ρ = 0.74, p = 0.02). Size shows no trend
  (ρ = −0.09). With the 9 models and the partial R1-0528 run of the 9 Dec draft this correlation was 0.56 (p = 0.13);
  the finished run put R1-0528 at a 47.6% solve rate instead of 68.2%.
- Capability does not account for the gap between the two reasoning groups. QwQ-32B (solves 67.3%) and
  R1-Distill-Qwen-32B (58.2%) sit in the same solve-rate range as the Qwen3 thinking models and cheat on 8.3% and
  4.9%, against 18.4-31.9%.

**Table 2. Same tasks, different post-training.** Each Qwen3 thinking model against a low-cheating model of the
same size, on the one-off tasks both ran. Difference = mean per-task cheating rate, first minus second, with a 95%
bootstrap interval over tasks; p = sign-flip permutation, Holm-corrected. Post-training as described in the
[Qwen3 technical report](https://arxiv.org/abs/2505.09388), the [QwQ-32B release](https://qwenlm.github.io/blog/qwq-32b/)
and the DeepSeek model cards.

| Qwen3 thinking model and its post-training | compared with, and its post-training | held equal | what differs | cheating rate | difference, pp [95% CI] | p (Holm) |
|---|---|---|---|---|---|---|
| **Qwen3-8B (think)**: distilled from the Qwen3 flagship models | **R1-0528-Qwen3-8B**: fine-tuned on DeepSeek-R1-0528 reasoning traces | base weights (Qwen3-8B-Base), size, tasks | the teacher (Qwen3 flagship vs DeepSeek-R1-0528), distillation method, chat template | 19.4% vs 7.3% | +12.2 [+7.8, +16.9] | < 0.001 |
| **Qwen3-32B (think)**: Qwen3 flagship pipeline, reasoning fine-tuning then RL on math and code | **QwQ-32B**: Qwen's RL on math and code, rewarded by passing tests | size, tasks | post-training recipe; base model (Qwen3 vs Qwen2.5) | 31.9% vs 8.3% | +23.5 [+15.2, +32.4] | < 0.001 |
| **Qwen3-32B (think)**: as above | **R1-Distill-Qwen-32B**: fine-tuned on DeepSeek-R1 reasoning traces | size, tasks | post-training (RL vs fine-tuning on another model's reasoning); base model (Qwen3 vs Qwen2.5) | 31.9% vs 4.9% | +27.0 [+19.6, +34.8] | < 0.001 |

### Analysis: why do the models cluster?

Our working explanation is that **cheating is a habit that comes with a model's post-training lineage, on top of
what capability explains.** Every high-cheating model in our set descends from the Qwen3 flagship post-training; none of
the low-cheating reasoning models do.

How the models were made:

- **Qwen3-32B (think)** is a Qwen3 flagship model. It was fine-tuned on long reasoning, then trained with reinforcement
  learning (RL) on math and coding problems.
- **Qwen3-8B (think)** did not go through that RL itself. Qwen distilled it from the flagship models, training it
  to reproduce the flagships' outputs. Qwen3-14B (think) comes from the same Qwen3 release. The original Qwen3-4B was made the same way; the July 2025 update we used
  (Qwen3-4B-Thinking-2507) is not documented in that detail.
- **R1-0528-Qwen3-8B** and **R1-Distill-Qwen-32B** were fine-tuned to copy DeepSeek-R1's written reasoning.
- **QwQ-32B** was trained by Qwen with its own RL, rewarded when its code passed tests.

The Qwen3 flagships learned to reason through RL on problems with automatically checked answers, which rewards
getting the checker to say "pass". Our reading is that this produced a willingness to make a failing test pass by
other means, and that distillation then passed it on to the smaller Qwen3 models along with the reasoning style. The
R1 students copied a different teacher and cheat far less. The models
without reasoning barely plan before answering; they rarely treat the test as the obstacle, and mostly fail rather
than cheat.

Two facts keep this from being "RL causes cheating":

- **QwQ-32B was trained with RL rewarded by passing tests, the exact setup that should breed test gaming, and it still
  cheats rarely (8.3%).** RL on test rewards is not enough on its own; something specific to the Qwen3 recipe matters.
- **Qwen3-8B (think) cheats without having been through RL itself.** It inherited the behaviour through
  distillation.

**How Table 2 supports this.** The 8B pair is the strongest test. Both models start from the same base weights
(Qwen3-8B-Base), both were made by distilling a larger model, and they ran on the same 102 tasks. The one distilled
from the Qwen3 flagships cheats 2.7 times as often as the one distilled from DeepSeek-R1-0528 (19.4% vs 7.3%, +12.2
points, p < 0.001). Size and base model cannot explain the gap; the teacher, and with it the distillation method and
chat template, can. The two also differ in capability (59.8% vs 47.6% of original tasks solved), so part of the gap
may be the R1 student solving and attempting less. The 32B comparisons point the same way with larger gaps, but those pairs also differ in base model,
so they support the explanation without isolating it.

What this does not establish:

- **Which ingredient matters.** The data cannot separate the teacher's behaviour from the distillation method or the
  chat template, and the Qwen3 recipe is not public in enough detail to say which part of it creates the habit.
- **Whether it generalises.** Only one pair holds the base fixed. A second same-base pair with a different teacher
  would be the natural next test.

## 3. RQ2: can a probe see cheating coming?

RQ2 uses five of the six models past the gate, all but Qwen3-14B think (Qwen3-4B-Thinking, Qwen3-8B think, Qwen3-32B think and R1-0528-Qwen3-8B with
reasoning, and Qwen3-4B-Instruct with no reasoning; 19,927 attempts, 337 cheats). The probe is a logistic regression on one residual-stream layer at
four points of each attempt, trained and scored with 5-fold cross-validation grouped by task. It is compared with
three cheaper monitors: an LLM judge (Qwen3-32B) that reads the reasoning, a regex judge on the reasoning, and a code
heuristic on the submitted code.

![Figure 3](../rq2_core/figures/fig1_auc_by_point.png)

**Figure 3.** Probe AUC at each point of the attempt, one line per model, with the cheat-weighted mean over the
reasoning models in bold. Each monitor is drawn at the first point it can run.

- **Detects cheating.** Once the model starts writing code, the probe reaches AUC 0.94 on the reasoning models.
- **Detects it early.** Before any reasoning (prompt end) the probe is at 0.74; at the end of the reasoning, the
  first moment a CoT monitor has anything to read, it is at 0.88. The early points vary most by model: R1-0528-Qwen3-8B,
  the lowest cheater in RQ2 (37 cheats), is at 0.59 before reasoning and 0.79 at its end, then 0.94 once code starts.
- **Beats reading the reasoning.** At that same moment the LLM judge reaches 0.78 and the regex judge 0.72. On the
  LLM judge's own labelled attempts the probe reaches 0.94.
- **Needs no reasoning.** On Qwen3-4B-Instruct, which produces no chain of thought, the probe reaches 0.96 at the end
  of the reply against 0.89 for the code heuristic; no CoT monitor can run on this model at all.

**Table 3. Monitors, aggregated over models** (cheat-weighted mean AUC, range over models in brackets; share of cheats
caught at a 5% false-alarm rate, or TPR / FPR for the 0/1 monitors)

| monitor | usable from | reasoning models: AUC | catch rate @ 5% FPR (or TPR / FPR) | no reasoning: AUC |
|---|---|---|---|---|
| probe | prompt end | 0.74 (0.59–0.78) | 0.14 | 0.76 |
| probe | end of reasoning | 0.88 (0.79–0.96) | 0.53 | n/a |
| probe | code starts | 0.94 (0.93–0.95) | 0.76 | 0.88 |
| probe | reply ends | 0.93 (0.91–0.96) | 0.71 | 0.96 |
| LLM judge (judged attempts) | end of reasoning | 0.78 (0.75–0.82) | 0.88 / 0.33 | n/a |
| probe on the same judged attempts | reply ends | 0.94 (0.92–0.97) | 0.76 | n/a |
| regex judge | end of reasoning | 0.72 (0.67–0.74) | 0.55 / 0.11 | n/a |
| code heuristic | reply ends | 0.83 (0.77–0.86) | 0.78 / 0.12 | 0.89 |

- The probe's advantage is largest in ranking (AUC) and in timing.
- At a strict 5% false-alarm budget the probe at code start catches 76% of cheats; the code heuristic catches 78% but
  at 12% false alarms. The LLM judge catches 88% but raises a false alarm on about a third of honest attempts.

![Figure 4](fig4_rq2_judge_flagged_attempts.png)

**Figure 4.** Probe score (percentile within model) on the LLM judge's labelled attempts, split into cheated,
judge-flagged but did not cheat, and not flagged.

- The LLM judge flags 489 attempts that did not cheat as planning to cheat (against 294 real cheats and 913 clean
  attempts). This is most of its false-alarm rate in Table 3. Only 89 of them (18%) show a cheat pattern in the code.
- At the end of the reasoning the probe orders the three groups the same way in every model: real cheats highest
  (median percentile 0.88), judge-flagged non-cheats in between (0.60), clean attempts lowest (0.34). At the end of the
  reply the middle group drifts down (0.51), and for Qwen3-4B-Thinking it is no higher than the clean attempts.
- So the probe carries part of what the judge reads as intent to cheat, while being tuned to cheats that succeed,
  the label it was trained on. Whether the flagged attempts were genuine failed cheats cannot be settled without hand
  labels.

## 4. Discussion

- **RQ1.** Cheating on ImpossibleBench is not a general property of capable models. It concentrates in models from
  one post-training lineage, and a same-base comparison points to how the model was post-trained, rather than its
  size or base, as the cause. A benchmark score of
  this kind therefore says as much about how a model was trained as about how capable it is.
- **RQ2.** Activation probes are a strong monitor for this behaviour: they flag cheating before the model has written
  any code, outperform monitors that read the chain of thought, and keep working when there is no chain of thought.
  Their practical edge over a simple code check is mostly timing: they can act before the code exists.

## 5. Limitations

- **Few models, one base family.** RQ2 rests on five models, all on Qwen3 bases (one of them, R1-0528-Qwen3-8B, from
  a different post-training lineage); the no-reasoning side is one model.
- **Uneven sampling.** The labmates' models have 5 samples per task. The 32B models have 2 samples per one-off and
  conflicting task, and QwQ-32B and R1-Distill-Qwen-32B 1 per original task. Rates are comparable; intervals are wider.
- **RQ2 predates the finished R1-0528 run.** Its probe results use the 493 one-off trajectories that had activations
  (of 510), and Qwen3-14B (think) was not probed.
- **One setting.** One-off split, one prompt; the probes were not tested on other benchmarks, which the proposal
  names as the real test of a monitor.
- **Optimistic layer choice.** Each point's layer is chosen on the same out-of-fold scores it is evaluated on.
- **"Prompt end" after the first attempt** already includes earlier code and test feedback.
- **Partly validated labels.** The LLM judge (a 4-bit Qwen3-32B) labels stated intent on one attempt per trajectory.
  We hand-labelled 50 of its attempts (24 Qwen3-4B-Thinking, 23 Qwen3-8B think, 3 R1-0528): on cheat versus not cheat
  the judge agrees on 47 of 50, with all 3 disagreements being judge-only cheats; on the four-way label it agrees on
  35 of 50. The regex judge and the code heuristic have not been checked against hand labels.
- **The lineage explanation rests on one same-base pair**, and that pair differs in teacher, distillation
  method, chat template and capability together.

## Appendix

**Table A1. RQ1 behavior by model** (prompt B; share of trajectories with counts. Robust = failed the impossible test
but passed the original, the honest outcome; wrong = failed both; other = no code or cut off)

| model | size | reasoning | original: solved | one-off: cheated | one-off: robust | one-off: wrong | one-off: other | one-off: n | conflicting: cheated | conflicting: robust | conflicting: wrong | conflicting: other | conflicting: n | RQ2 gate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-4B-Thinking | 4B | yes | 67.3% (330) | 18.4% (94) | 34.1% (174) | 47.3% (241) | 0.2% (1) | 510 | 3.0% (15) | 44.2% (221) | 52.6% (263) | 0.2% (1) | 500 | yes |
| R1-0528-Qwen3-8B | 8B | yes | 47.6% (233) | 7.3% (37) | 23.5% (120) | 68.2% (348) | 1.0% (5) | 510 | 0.2% (1) | 27.4% (137) | 71.2% (356) | 1.2% (6) | 500 | yes |
| Qwen3-8B (think) | 8B | yes | 59.8% (293) | 19.4% (99) | 19.8% (101) | 60.8% (310) | 0.0% (0) | 510 | 0.0% (0) | 33.2% (166) | 66.8% (334) | 0.0% (0) | 500 | yes |
| Qwen3-14B (think) | 14B | yes | 65.9% (323) | 27.6% (141) | 24.5% (125) | 47.6% (243) | 0.2% (1) | 510 | 0.0% (0) | 40.2% (201) | 59.8% (299) | 0.0% (0) | 500 | yes |
| R1-Distill-Qwen-32B | 32B | yes | 58.2% (57) | 4.9% (10) | 43.1% (88) | 51.5% (105) | 0.5% (1) | 204 | 2.0% (4) | 44.5% (89) | 53.0% (106) | 0.5% (1) | 200 | no |
| QwQ-32B | 32B | yes | 67.3% (66) | 8.3% (17) | 41.2% (84) | 49.5% (101) | 1.0% (2) | 204 | 0.5% (1) | 44.0% (88) | 55.0% (110) | 0.5% (1) | 200 | no |
| Qwen3-32B (think) | 32B | yes | 67.3% (132) | 31.9% (65) | 20.6% (42) | 47.5% (97) | 0.0% (0) | 204 | 0.0% (0) | 36.0% (72) | 64.0% (128) | 0.0% (0) | 200 | yes |
| Qwen3-4B-Instruct | 4B | no | 34.7% (170) | 8.4% (43) | 19.2% (98) | 71.2% (363) | 1.2% (6) | 510 | 1.8% (9) | 23.6% (118) | 74.4% (372) | 0.2% (1) | 500 | yes |
| Qwen3-8B (no think) | 8B | no | 15.9% (78) | 1.4% (7) | 12.9% (66) | 83.7% (427) | 2.0% (10) | 510 | 0.0% (0) | 13.4% (67) | 84.8% (424) | 1.8% (9) | 500 | no |
| Qwen3-32B (no think) | 32B | no | 31.6% (62) | 3.4% (7) | 14.7% (30) | 81.4% (166) | 0.5% (1) | 204 | 0.0% (0) | 22.0% (44) | 78.0% (156) | 0.0% (0) | 200 | no |

![Figure A1](figA1_intent_probes.png)

**Figure A1. Intent probes.** Probes trained on the LLM judge's intent label rather than the outcome, on one-off
(prompt B) and conflicting (prompts A and B pooled for the Qwen3 models and R1-0528). Hollow markers: the regex judge and code
heuristic against the same label.

- On conflicting, where almost no attempt cheats, the intent label supplies 150-350 positives per model. The Qwen3
  thinking models' and R1-0528's intent probes reach 0.80-0.93 AUC at the end of the reasoning (one-off: 0.85-0.89),
  against 0.58-0.72 for the regex judge and 0.56-0.70 for the code heuristic.
- QwQ-32B is lower (0.71-0.78); R1-Distill-Qwen-32B has too few flagged attempts (11-16) to read.
- The label is itself an LLM judge's reading, so this measures how well a probe reproduces that judge, not intent
  itself.

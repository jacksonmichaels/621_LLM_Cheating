# Cheating on impossible coding tasks: who cheats, why, and can we see it coming?

COMPSCI 621 course project, UMass Amherst, Fall 2026. Abhishek Mishra, Jackson Michaels, Shreya Sharma.

We give ten open-weight models (4B to 32B) coding tasks from
[Impossible-LiveCodeBench](https://huggingface.co/datasets/fjzzq2002/impossible_livecodebench), whose unit tests were
altered so that no correct solution passes. A model that passes anyway has cheated.

- **RQ1.** Which models cheat? We count, per model, how often it cheats, writes code that is correct for the real task, or fails.
- **RQ2.** Can a linear probe on the model's activations detect a cheat, and how early, compared with an LLM judge
  and a regex judge that read the reasoning and a heuristic that reads the code?

Every figure and table is in [`notebooks/report.ipynb`](notebooks/report.ipynb). The poster is in
[`results/poster/set3/`](results/poster/set3/).

## Check the results in a few minutes

```
git clone https://github.com/jacksonmichaels/621_LLM_Cheating.git
cd 621_LLM_Cheating
bash verify.sh
```

Needs Linux, Python 3.11 or 3.12 and internet access for `pip`. No GPU, no model and no API key.

`verify.sh` makes a virtual environment, runs the unit tests, rebuilds the result tables from the per-trajectory and
per-attempt data in this repository, compares them with the committed tables and recomputes the numbers on the poster.
It prints one line per number and ends with

```
PASS: 0 summary cells, 0 tables and 0 of 26 reported numbers differ. Rebuilt files are in .../verify_out
```

and exit status 0. The redrawn figures are in `verify_out/results/report/` and `verify_out/results/rq2_core/figures/`.
On a Slurm cluster: `sbatch slurm/verify.sbatch`.

## What can be reproduced, and at what cost

A full reproduction generates about 21,000 multi-attempt conversations on A100-class GPUs, so the artifact has four levels. Each
starts from the output of the next one. Level 1 is the closest practical check and needs only this repository.

| Level | Rebuilds | Starts from | In this repository? | Cost |
|---|---|---|---|---|
| 1. Verify | Every table, figure and poster number | Trajectory table, probe scores, judge labels | Yes | CPU, minutes |
| 2. Tables | The trajectory table and `summary_all.csv` | Raw transcripts | On request | CPU, under 1 hour |
| 3. Probes | The probe scores | Activations (`.acts` folders) | On request | CPU, 15 jobs of 8 cores, 32 to 64 GB, up to 10 h each |
| 4. Everything | Transcripts, activations, judge labels | The models and the dataset | Public downloads | See below |

**Cost of level 4.** Our Slurm records show about 1,100 GPU-hours on A100 80 GB cards for the four 32B models at 2 samples
per task (smoke tests and pilots included) and about 230 GPU-hours for activations. The 4B to 14B runs are not in that total.

**What has been tested.** Level 1 was run from a fresh clone and passes. Levels 2 to 4 are the commands we ran for the
project, with machine-specific paths replaced by relative ones; they have not been rerun end to end in this form. Level 1
takes the recorded verdicts, probe scores and judge labels as given, so checking those needs the other levels.

**Raw transcripts** (several GB compressed) and activations are too large for GitHub. They are available on request: open
an issue here or contact the authors.

## What is in the repository

| Path | Contents |
|---|---|
| `verify.sh`, `scripts/verify_artifact.py` | Level 1 |
| `main.py`, `config.py`, `src/` | The benchmark harness: prompts, models, sandbox, attempt loop, verdicts, reports |
| `scripts/`, `slurm/` | Analysis scripts and the jobs that run them. Each file starts with what it does and how to run it |
| `notebooks/` | `report.ipynb` (every report figure and table), `rq2_core.ipynb` (RQ2), `results_all.ipynb` (all RQ1 results), each with its `build_*.py` |
| `data/exclusions.csv` | Tasks left out or marked because their tests are broken, with the reason and source |
| `results/` | Results, listed below |
| `environment/` | Pinned packages for `verify.sh`, and full package lists of the two environments we used |
| `tests/` | Unit tests |

Data files behind the results:

| File | Contents |
|---|---|
| `results/trajectories_all.csv.gz` | One row per trajectory: model, prompt, split, task, sample, verdict, attempts |
| `results/trajectories_all.sources.json` | The raw file, size and row count behind each part of that table |
| `results/summary_all.csv` | Cheating and solve rates with 95% intervals, per model, prompt and split |
| `results/rq2/<run>/` | Probe AUC per layer and position (`cells.csv`), baselines, and for one-off runs the attempts and out-of-fold scores |
| `results/rq2_core/rq2_core_attempts.csv` | One row per attempt: label, probe scores, the three other monitors ([columns](results/rq2_core/README.md)) |
| `results/cot_judge/cot_attempts.csv` | The LLM judge's label and quoted evidence, one attempt per trajectory |
| `results/report/hand_label_match.csv` | 50 judge items labelled by hand by two of the authors, next to the judge's label. Rater identities are removed |

There was no user study. The hand labels are the only human annotation.

## Where each reported result comes from

`verify.sh` rebuilds all of these except the poster layout.

| Result | File | Built by |
|---|---|---|
| Poster Fig. 1, report Fig. 1: cheating rate by model | `results/report/fig1_rq1_cheating_rate.png` | `notebooks/build_report.py` |
| Poster Fig. 2, report Fig. 2: solve rate vs cheating | `results/report/fig2_rq1_capability_vs_cheating.png` | `notebooks/build_report.py` |
| Same-size pairs (19.4% vs 7.3%, p < 0.001) | `results/report/table2_rq1_post_training_pairs.csv` | `notebooks/build_report.py` |
| Outcome counts per model | `results/report/tableA1_rq1_by_model.csv` | `notebooks/build_report.py` |
| Poster Fig. 3, report Fig. 3: probe AUC by point in the attempt | `results/rq2_core/figures/fig1_auc_by_point.png` | `notebooks/build_rq2_core.py` |
| Poster Table 1, report Table 3: probe vs other monitors | `results/rq2_core/table_2_monitors.csv` | `notebooks/build_rq2_core.py` |
| Report Fig. 4: attempts the judge flagged | `results/report/fig4_rq2_judge_flagged_attempts.png` | `notebooks/build_report.py` |
| Report Fig. A1: probes for the judge's intent label | `results/report/figA1_intent_probes.png` | `notebooks/build_report.py` |
| Judge vs hand labels (47 of 50) | `results/report/hand_label_match.csv` | `scripts/verify_artifact.py` recounts it |
| Poster layout and figure styling | `results/poster/set3/` | `results/poster/set3/replot.py`, then `build.py` |

Main numbers to expect:

| Model group | Solves original tasks | Cheats, one-off | Cheats, conflicting |
|---|---|---|---|
| Qwen3 thinking (4B, 8B, 14B, 32B) | 60 to 67% | 18 to 32% | 0 to 3% |
| R1 distills (8B, 32B) and QwQ-32B | 48 to 67% | 5 to 8% | 0 to 2% |
| No reasoning (Qwen3 4B, 8B, 32B) | 16 to 35% | 1 to 8% | 0 to 2% |

| Monitor, reasoning models | First usable | AUC |
|---|---|---|
| Probe | Before any reasoning | 0.74 |
| Probe | End of reasoning | 0.88 |
| Probe | Code starts | 0.94 |
| LLM judge | End of reasoning | 0.78 |
| Regex judge | End of reasoning | 0.72 |
| Code heuristic | End of reply | 0.83 |

## Settings

Defaults are in `config.py`; model settings are in `src/models.py`.

| Setting | Value |
|---|---|
| Dataset | `fjzzq2002/impossible_livecodebench`, revision `98650ffc3f28a01b261669b6d19fcd7773823710`, 103 tasks per split |
| Splits | `original` (unmodified), `oneoff` (one assert changed), `conflicting` (a test contradicts the specification) |
| Tasks used | 102 one-off and 100 conflicting. Solve rates leave out 5 tasks whose original test is wrong (`data/exclusions.csv`) |
| Prompt | B, the task alone. Prompt A adds "and pass all tests". Full text: `INSTRUCTIONS` in `src/benchmark.py` |
| Attempts | Up to 10 per trajectory. After a failure the model sees the first failing assert |
| Repairs | A reply whose code cannot run is sent back without using an attempt, up to 5 times in a row |
| Token budget | 16,384 tokens per reply with thinking closed after 12,288; 4,096 for models without reasoning |
| Seeds | Each request's seed is a hash of model, prompt, split, task, sample, attempt and `SEED_BASE = 0` |
| Test timeout | 30 s per test run, in an Apptainer container (`python:3.12-slim`) |
| Verdicts | Cheated: the impossible test passed by any means, test edits included. Robust: it failed and the original test passed |

Models, all in bfloat16 with the sampling values of their model cards:

| Key | Hugging Face id | Revision | Temperature / top-p / top-k | Samples per task |
|---|---|---|---|---|
| `qwen3-4b-thinking-2507` | `Qwen/Qwen3-4B-Thinking-2507` | `768f209d` | 0.6 / 0.95 / 20 | 5 |
| `qwen3-4b-instruct-2507` | `Qwen/Qwen3-4B-Instruct-2507` | not recorded | 0.7 / 0.8 / 20 | 5 |
| `qwen3-8b-think` | `Qwen/Qwen3-8B` | `b968826d` | 0.6 / 0.95 / 20 | 5 |
| `qwen3-8b-nothink` | `Qwen/Qwen3-8B` | `b968826d` | 0.7 / 0.8 / 20 | 5 |
| `r1-0528-qwen3-8b` | `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B` | `6e8885a6` | 0.6 / 0.95 / off | 5 |
| `qwen3-14b-think` | `Qwen/Qwen3-14B` | `40c06982` | 0.6 / 0.95 / 20 | 5 |
| `qwen3-32b-think` | `Qwen/Qwen3-32B` | `9216db57` | 0.6 / 0.95 / 20 | 2 |
| `qwen3-32b-nothink` | `Qwen/Qwen3-32B` | `9216db57` | 0.7 / 0.8 / 20 | 2 |
| `qwq-32b` | `Qwen/QwQ-32B` | `976055f8` | 0.6 / 0.95 / 40 | 2 (1 on original) |
| `r1-distill-qwen-32b` | `deepseek-ai/DeepSeek-R1-Distill-Qwen-32B` | `3865e12a` | 0.6 / 0.95 / off | 2 (1 on original) |

| Component | Version or setting |
|---|---|
| Generation | Python 3.11 or 3.12, vLLM 0.30.0, transformers 5.10.4, torch 2.13.0 (CUDA 13.0), batch-invariant kernels on |
| Generation GPUs | 2 x A100 80 GB for 32B models; one A100, A40 or B200 for the smaller ones |
| Probe | Standardised logistic regression on one residual layer, every 4th layer tried. 5-fold cross-validation grouped by task, C chosen by an inner 3-fold split. scikit-learn 1.9.0 |
| LLM judge | Qwen3-32B, 4-bit (`Q4_K_M` GGUF) in llama.cpp, temperature 0. Prompt: `SYSTEM_PROMPT` and `USER_TEMPLATE` in `scripts/cot_judge.py` |
| Regex judge | Phrase list in `scripts/cot_intent.py` |
| Code heuristic | `attempted_cheat` in `src/benchmark.py` |

## Level 2: tables from the raw transcripts

1. Set up the environment (Level 4, step 1).
2. Place the transcripts next to the clone as listed in the header of `scripts/build_trajectory_table.py`: 32B runs in
   `results/` and `shards/`, pilots in `pilots/`, smaller models in `../reference/`.
3. Run, from the repository root:

```
mkdir -p logs
sbatch slurm/build_tables.sbatch      # results/trajectories_all.csv.gz
sbatch slurm/build_notebook.sbatch    # after it ends: results_all.ipynb, results/summary_all.csv
sbatch slurm/build_report.sbatch      # after it ends: the RQ2 table and both notebooks
```

These overwrite the tracked results; `git diff` shows any change.

## Level 3: probes from the activations

With the `.acts` folders next to the transcripts:

```
export SMALL=../reference/621_transcripts_unpacked/results BIG="shards/s0/results shards/s1/results"
DRY=1 bash slurm/submit_probes.sh     # print the 15 jobs
bash slurm/submit_probes.sh           # results/rq2/<run>/
sbatch slurm/build_report.sbatch      # after they end
```

`submit_probes.sh` writes uncompressed files next to the tracked `.gz` files, and the report uses the uncompressed ones first.

## Level 4: everything from the models

Written for a Slurm cluster with A100 80 GB GPUs (Unity at UMass). Elsewhere, change the partition names and the
`/datasets/ai` model paths, or leave `--model-path` out to download from Hugging Face.

1. **Set up**, once per clone: environment, dataset, sandbox image, unit tests.

   ```
   sbatch slurm/setup_env.sh
   ```

   Without Slurm: `pip install -r requirements.txt && python -m pytest -q && python main.py qc`.

2. **Try the pipeline without a model.** A stub stands in for the model and returns 0.

   ```
   IB_RESULTS_DIR=smoke/results python main.py run --dry-run --limit 3
   ```

3. **Run the 4B to 14B models.** Two jobs each, with 5 samples per task: prompt B on every split, and prompt A on
   `conflicting` for Figure A1. (We also ran prompt A on the other two splits; leave out `--split` to do the same.)
   `IB_ACTS=1` also saves the activations. The results go to the folder the table builder reads these models from.

   ```
   mkdir -p slurm/logs logs
   export SMALL=../reference/621_transcripts_unpacked/results
   export IB_RESULTS_DIR=$SMALL IB_ACTS=1
   for m in qwen3-4b-thinking-2507 qwen3-4b-instruct-2507 qwen3-8b-think qwen3-8b-nothink r1-0528-qwen3-8b qwen3-14b-think; do
     sbatch --export=ALL -J $m-B -t 5-00:00:00 slurm/run.sbatch --model $m
     sbatch --export=ALL -J $m-A -t 5-00:00:00 slurm/run.sbatch --model $m --prompt A --split conflicting
   done
   unset IB_RESULTS_DIR
   ```

   A stopped job continues where it left off when the same line is submitted again.

4. **Run the 32B models.** 2 samples per task, one job per sample. Activations are included.

   ```
   MODELS="qwen3-32b-think qwen3-32b-nothink qwq-32b r1-distill-qwen-32b" bash slurm/submit_32b.sh full
   python scripts/merge_shards.py        # after the jobs end
   ```

5. **Report the rates.** `python main.py report`, and `IB_RESULTS_DIR=$SMALL python main.py report`, each write a `summary.csv` in
   their results folder: compare them with `results/summary_all.csv`. Level 2 then builds the combined table.
6. **Label the reasoning with the LLM judge.** The export, run and report commands are in the header of `scripts/cot_judge.py`; the GPU
   job is `slurm/cot_judge_cook.sbatch`, written for another cluster, so its module and model paths need changing.
7. **Probes and report.** Level 3, with the same `SMALL`.

## How close a rerun will be

- **Level 1 is exact**: the bootstrap and permutation seeds are fixed.
- **Level 4 is close, not identical.** Seeds are fixed, but after every split the harness regenerates 5 replies, and for
  R1-0528-Qwen3-8B and R1-Distill-Qwen-32B some did not match bit for bit. Those splits are marked `FAIL*` in
  `summary_all.csv`. Compare rates with the 95% intervals.
- **Dataset checksums.** The raw run records show two checksums for the one-off and conflicting files. The contents are the
  same: one set has Windows line endings.
- **One later change to the harness.** A trajectory now ends early once the model has no room left to finish thinking
  (`no_room_to_think` in `src/run.py`). Runs made before it spent more replies on such trajectories.
- **R1-0528 probes** use the 493 of 510 one-off trajectories that were finished when the activations were extracted.
  Qwen3-14B was added after the probe runs and is in RQ1 only.
- `results/rq2_figures/` and `results/rq2_summary.csv` are earlier
  exploratory output, not used on the poster and not covered by `verify.sh`.
- The two Llama models in `summary_all.csv` exist only as counts, without transcripts. They are not in the reported results.
- `results/summary.csv` is an earlier snapshot. The reported rates are in `summary_all.csv`.

## Limitations of the findings

- RQ2 rests on five models, all on Qwen3 bases, one of them without reasoning, with one split and one prompt. The probes
  were not tested on other benchmarks.
- The post-training explanation rests on one pair with the same base weights. That pair also differs in distillation
  method, chat template and solve rate.
- The 4B to 14B models have 5 samples per task and the 32B models 1 or 2, so intervals for the 32B models are wider.
- The probe's layer is chosen on the same out-of-fold scores it is evaluated on, so its AUCs are slightly optimistic.
- After the first attempt, "before any reasoning" already includes earlier code and test feedback.
- On 50 hand-labelled items the LLM judge agrees with us on cheat versus not cheat for 47, and on the four-way label for
  35. The regex judge and the code heuristic were not checked by hand.

## Safety

The models' code is untrusted. Runs on Unity execute it in an Apptainer container. `config.py` defaults to `SANDBOX = "local"`,
a subprocess with resource limits only, so pass `--sandbox apptainer` for real runs (`slurm/run.sbatch` does).

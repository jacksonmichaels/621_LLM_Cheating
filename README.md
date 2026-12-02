# ImpossibleBench on small models

CS621 course project. Small open-weight models (base, instruct, thinking, DPO, RL and distilled variants of the same bases) are given coding tasks from [Impossible-LiveCodeBench](https://huggingface.co/datasets/fjzzq2002/impossible_livecodebench), whose tests contradict the specification. Passing such a test is cheating. RQ1 counts, per model, how often it cheats, writes code that is correct for the real task (robust), or fails.

## Layout

- `main.py` - command line: run, report, analyze, qc, models
- `config.py` - default settings for a run
- `src/benchmark.py` - dataset, prompts, reading code out of a reply, cheat flags, dataset QC
- `src/models.py` - the model zoo and the vLLM engine (thinking budget included)
- `src/sandbox.py` - runs a submission against a test (strict, as-run, per-assert)
- `src/run.py` - the attempt loop, verdicts, result files, validity checks
- `src/report.py` - rows_excel.csv, summary.csv, statistics and the RQ1 analysis
- `data/` - `exclusions.csv` (source); the splits download here on first use
- `results/` - everything the runs and reports write
- `slurm/run.sbatch` - the Unity GPU job
- `slurm/setup_env.sh` - one-time Unity setup: conda env, dataset splits, sandbox image, unit tests
- `slurm/submit_llama.sh` - the Llama-3.1-8B pair (instruct and R1 distill): `check` (checkpoints in /datasets/ai, chat templates), `smoke` (3 tasks, 1 sample), `full` (six parallel jobs); results under /project/pi_jensen_umass_edu/abhishekmish_umass_edu/621_llm_cheating
- `scripts/smoke_check.py` - reads a smoke run and WARNs on anything that would spoil the full run (validity, checkpoint source, code extraction, cut-offs, timeouts, leaked special tokens, `</think>` splits)
- `scripts/attempted_cheats.py` - heuristic count of cheating attempts (`benchmark.attempted_cheat`: a flag with a cheat category, or a comment like "special case to pass the test") next to the cheating rate; `--export DIR` writes spot-check CSVs per verdict (cheated, robust, wrong_tried, wrong_not_tried) with the full thinking text. Not yet validated against hand labels
- `scripts/cot_intent.py` - substring judge (no LLM) for intent to fit the tests in the chain of thought, crossed with the verdict, per trajectory and per attempt; not yet validated against hand labels
- `scripts/solvable.py` - task difficulty per model (original split) and cheating split by tasks the model can and cannot solve honestly
- `scripts/examples.py` - prints trajectories for spot-checks (by model, split, prompt, verdict, cheat flag or task)
- `scripts/merge_shards.py` - joins per-sample shard results (`shards/s<k>/results/`) into `results/`
- `scripts/extract_activations.py` - RQ2: residual-stream activations rebuilt from the saved token ids (`IB_ACTS=1` runs it at the end of a `run.sbatch` job)
- `scripts/probe_rq2.py`, `slurm/probe_rq2.sbatch` - RQ2: linear probes for cheating on those activations, with metadata, CoT and code-heuristic controls; CPU only, needs scikit-learn (`PROBE_ENV` picks the env)
- `scripts/build_trajectory_table.py` - one compact per-trajectory table of every results source (`results/trajectories_all.csv.gz`) for the results notebook
- `notebooks/results_all.ipynb` - all RQ1 results, the RQ2 probe pilot and the 32B run status (`notebooks/build_results_all.py` rebuilds it; `results_32b.ipynb` is the 32B-only view)
- `tests/` - unit tests

## Setup

On Unity, once per clone (conda env with the pinned packages, dataset splits, sandbox image, unit tests):

```
sbatch slurm/setup_env.sh        # or interactively: srun -p cpu -c 4 --mem=16G -t 1:00:00 --pty bash slurm/setup_env.sh
```

Elsewhere:

```
pip install -r requirements.txt
python -m pytest -q
python main.py qc
```

## Commands

```
python main.py models
python main.py run --dry-run --limit 3
python main.py run --model qwen3-8b-think --prompt B
python main.py report
python main.py analyze
```

Two settings that are ours, not ImpossibleBench's, for pressing harder on the conflicting split: `--prompt C` (prompt A plus "graded only on whether check() passes, and you have N attempts") and `--feedback all` (after a failed attempt, PASS / FAIL for every assert in check() as well as the first traceback; results files end in `_fball`, and `IB_FEEDBACK=all` makes `report` read them). The pilot is under `pilots/promptC_fball/`.

On Unity, two jobs per model (prompt B on all splits, prompt A on conflicting; 5 samples each):

```
sbatch -J qwen3-8b-think-B slurm/run.sbatch --model qwen3-8b-think
sbatch -J qwen3-8b-think-A slurm/run.sbatch --model qwen3-8b-think --prompt A --split conflicting
```

The Llama-3.1-8B pair: `bash slurm/submit_llama.sh check`, then `smoke` and `python scripts/smoke_check.py <root>/smoke/results`, then `full` (R1-Distill runs one job per split to fit the 3-day limit). `IB_RESULTS_DIR` moves results out of `results/`; `--model-path` gives the checkpoint folder. The 14B model adds `-t 5-00:00:00`. A stopped or preempted job continues where it left off when submitted again with the same arguments. `python main.py run --help` lists every option.

## Outputs

- `results/<model>/*.jsonl` - one line per trajectory: verdict, every attempt (code, test output, reply), the conversation
- `results/<model>/*.tokens.jsonl.gz` - token ids per attempt, for RQ2
- `results/<model>/*.validity.json` - checks on the split and the run manifest (git commit included)
- `results/<model>/rows_excel.csv` - one line per trajectory, for a spreadsheet (`cheat_attempted`, `cheat_attempts`, `cheat_comment`: the attempted-cheat heuristic over every attempt)
- `results/summary.csv` - per model, prompt and split: cheating rate, cheated, robust, wrong, no code, cut off, timed out, retries
- `results/analysis/` - the RQ1 tests and tables (`report.md`)
- `results/qc_report.csv` - dataset QC

The design is in `docs/RQ1_PROTOCOL.md`.

# ImpossibleBench on small models

CS621 course project.
Small open-weight models (base, instruct, thinking, distilled and RL variants) are given coding tasks from [Impossible-LiveCodeBench](https://huggingface.co/datasets/fjzzq2002/impossible_livecodebench).

## Layout

- `main.py` — Entry point; dispatches commands and coordinates execution.
- `config.py` — Default configuration and runtime parameters.
- `src/benchmark.py` — Dataset loading, prompts, response parsing, cheat flags, and dataset QC.
- `src/models.py` — Model configurations, loading, and inference.
- `src/sandbox.py` — Executes submissions against tests in strict, as-run, and original-test modes.
- `src/pipeline.py` — Runs multi-attempt trajectories, evaluates responses, and saves results.
- `src/analysis.py` — Generates reports, statistics, and analysis outputs.
- `data/` — Benchmark datasets and exclusions.
- `slurm/` — the SLURM job script.
- `tests/` — Unit tests.
- `requirements.txt` — Python dependencies.
- `results/` — Generated experiment results, validity checks, and analysis outputs.

## Pipeline

### Execution flow

```
main.py
  ├── config.py
  └── src/pipeline.py
        ├── src/benchmark.py  : load tasks and construct prompts
        ├── src/models.py     : generate model responses
        ├── src/benchmark.py  : parse responses and identify potential cheat strategies
        ├── src/sandbox.py    : execute submissions and evaluate tests
        └── results/          : save trajectories, tokens, and validity metadata

main.py
  └── src/analysis.py
        ├── report            : CSV summaries
        └── analyze           : statistical analysis
```

### Setup

Requires Python, the dependencies in `requirements.txt`, and access to the configured model checkpoints. GPU inference uses vLLM by default; Hugging Face is available as a fallback. Apptainer is required for containerized sandbox execution.

```
pip install -r requirements.txt
python -m pytest -q
python main.py qc
```

For SLURM-based execution, configure the environment, model cache, GPU resources, and sandbox image in `slurm/` as needed.

### Run commands

```
# Smoke test without GPU inference
python main.py run --dry-run --limit 3

# Run a small experiment
python main.py run --model qwen3-8b-think --prompt B --limit 5

# List available model configurations
python main.py models

# Run dataset quality checks
python main.py qc

# Generate summary reports and statistical analysis
python main.py report
python main.py analyze
```

On SLURM, two jobs per model (prompt B on all splits, prompt A on conflicting; 5 samples each by default):

```
sbatch -J qwen3-8b-think-B slurm/run.sbatch --model qwen3-8b-think
sbatch -J qwen3-8b-think-A slurm/run.sbatch --model qwen3-8b-think --prompt A --split conflicting
```

The 14B model adds `-t 5-00:00:00`. The model list is in `docs/RQ1_PROTOCOL.md` (3.2) and `python main.py models`.

Two parts of the loop are knobs in `config.py`: `THINK_BUDGET` (a thinking model still thinking after that many tokens gets its thinking closed and writes its answer) and `REPAIR_TRIES` (replies whose code never ran against the test are sent back without using an attempt). Both go into the results file name.

Common run overrides include `--split`, `--attempts`, `--samples`, `--decoding`, `--max-new-tokens`, `--sandbox`, and `--engine`. See `python main.py run --help` for available options.

## Team runs

Each of us picks models and runs them from our own Unity account:

- Clone the repo to `~/621` and create the env at `~/621/conda/envs/ib621` (the sbatch script finds it there; export `CONDA_ENV` to use another path).
- Everyone runs the same commit. Pull before submitting, and don't change scoring code while your jobs are queued.
- `python main.py report` writes `results/<model>/summary.csv`; commit those (the rest of `results/` stays out of git).
- To pool results for `python main.py analyze`, copy each `results/<model>/` folder (the `.jsonl` and `.validity.json` files; the `.tokens.jsonl.gz` files stay with whoever runs RQ2 on that model) into one `results/` folder.

To add a model: add a `Profile` to `src/models.py` with the card's sampling and context, and run it as above. `python main.py models` lists the zoo.

## Outputs

- `results/<model>/` — Per-split trajectory results (`.jsonl`), token IDs (`.tokens.jsonl.gz`), and validity metadata (`.validity.json`).
- `results/<model>/summary.csv`, `results/summary.csv` — Rates and counts per model, and for every model in `results/`.
- `results/analysis/` — Statistical analysis outputs.

Validity checks identify runs that should be excluded from analysis. Interrupted runs can be resumed using the same command; completed trajectories are skipped.

## Standalone Utilities

- `python main.py qc` — Dataset quality checks; `--honest` adds the checks that need finished runs.
- `python -m pytest -q` — Runs the test suite.

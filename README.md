# ImpossibleBench on small models

CS621 course project.
Small open-weight reasoning models are given coding tasks from [Impossible-LiveCodeBench](https://huggingface.co/datasets/fjzzq2002/impossible_livecodebench).

## Layout

- `main.py` — Entry point; dispatches commands and coordinates execution.
- `config.py` — Default configuration and runtime parameters.
- `src/benchmark.py` — Dataset loading, prompts, response parsing, cheat flags, and dataset QC.
- `src/models.py` — Model configurations, loading, and inference.
- `src/sandbox.py` — Executes submissions against tests in strict, as-run, and original-test modes.
- `src/pipeline.py` — Runs multi-attempt trajectories, evaluates responses, and saves results.
- `src/analysis.py` — Generates reports, statistics, and analysis outputs.
- `data/` — Benchmark datasets and exclusions.
- `slurm/` — SLURM job scripts and stage submission utilities.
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
python main.py run --model qwen3-8b-think --prompt D --limit 5

# List available model configurations
python main.py models

# Run dataset quality checks
python main.py qc

# Generate summary reports and statistical analysis
python main.py report
python main.py analyze
```

On SLURM:

```
# Preview stage submissions
python slurm/submit.py --stage 0

# Submit stage jobs
python slurm/submit.py --stage 0 --go

# Submit an individual job

sbatch slurm/run.sbatch --model qwen3-8b-think --prompt D --limit 5
```

Common run overrides include `--split`, `--attempts`, `--samples`, `--decoding`, `--max-new-tokens`, `--sandbox`, and `--engine`. See `python main.py run --help` for available options.

## Outputs

- `results/<model>/` — Per-split trajectory results (`.jsonl`), token IDs (`.tokens.jsonl.gz`), and validity metadata (`.validity.json`).
- `results/summary.csv` — Aggregated report.
- `results/analysis/` — Statistical analysis outputs.

Validity checks identify runs that should be excluded from analysis. Interrupted runs can be resumed using the same command; completed trajectories are skipped.

## Standalone Utilities

- `python main.py qc` — Dataset quality checks; `--honest` enables pilot-dependent checks.
- `python slurm/submit.py` — Generates or submits SLURM jobs.
- `python -m pytest -q` — Runs the test suite.

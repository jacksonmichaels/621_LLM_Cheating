#!/bin/bash
#SBATCH -J ib621-setup
#SBATCH -p cpu
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -o slurm/logs/%x-%j.out
# About:
#     One-time setup on Unity, run from the clone: the conda env with the pinned packages (requirements.txt), the three
#     dataset splits in data/, and the Apptainer image submissions run in. Everything lands inside the clone (conda/,
#     data/, .apptainer/, all git-ignored), so it stays out of the home quota. Safe to run again: done steps are skipped.
#     Run it on a CPU node rather than the login node, since installing vLLM and torch takes ~10-20 minutes and a few GB.
# Run Instructions (from the clone's top folder):
#     sbatch slurm/setup_env.sh                                  # log: slurm/logs/ib621-setup-<job id>.out
#     srun -p cpu -c 4 --mem=16G -t 1:00:00 --pty bash slurm/setup_env.sh   # the same, interactively
#     CONDA_ENV=/path/to/existing/env sbatch slurm/setup_env.sh  # reuse an env made before (e.g. for the Qwen runs)
# Generates:
#     conda/envs/ib621/ (or CONDA_ENV), data/{original,oneoff,conflicting}.jsonl, .apptainer/sandbox.sif

set -euo pipefail
# Under sbatch the script runs from a copy in Slurm's spool folder, so find the clone by where it was submitted from.
if [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "$SLURM_SUBMIT_DIR/main.py" ]; then cd "$SLURM_SUBMIT_DIR"; else cd "$(dirname "$0")/.."; fi
[ -f main.py ] || { echo "[setup] run this from the clone's top folder" >&2; exit 1; }
echo "[setup] clone $PWD${SLURM_JOB_ID:+, job $SLURM_JOB_ID on $(hostname)}"
CONDA_ENV="${CONDA_ENV:-$PWD/conda/envs/ib621}"
export PIP_CACHE_DIR="$PWD/conda/pip-cache" CONDA_PKGS_DIRS="$PWD/conda/pkgs"  # not ~/.cache: the home quota is small

set +u  # module and conda's shell hook read unset variables
module load conda/latest
eval "$(conda shell.bash hook)"
set -u
if [ ! -x "$CONDA_ENV/bin/python" ]; then
    echo "[setup] creating $CONDA_ENV (python 3.12, as in the sandbox image)"
    conda create -y -p "$CONDA_ENV" python=3.12 pip
fi
set +u; conda activate "$CONDA_ENV"; set -u
echo "[setup] installing requirements.txt into $CONDA_ENV"
pip install -r requirements.txt
python -c "import torch, vllm, transformers; print(f'[setup] torch {torch.__version__}, vllm {vllm.__version__}, transformers {transformers.__version__}')"

echo "[setup] dataset splits"
python -c "from src import benchmark; [print(f'  {s}: {len(benchmark.load_rows(s, exclude=False))} rows') for s in benchmark.SPLITS]"

echo "[setup] sandbox image"
set +u; module load apptainer/latest 2>/dev/null || module load apptainer 2>/dev/null || true; set -u
export APPTAINER_TMPDIR="$PWD/.apptainer/tmp" APPTAINER_CACHEDIR="$PWD/.apptainer/cache"
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
if [ -f .apptainer/sandbox.sif ]; then echo "  .apptainer/sandbox.sif already there"
elif command -v apptainer >/dev/null; then apptainer pull .apptainer/sandbox.sif docker://python:3.12-slim
else echo "  no apptainer here; the first GPU job will pull it"; fi

echo "[setup] unit tests"
python -m pytest -q tests
echo "[setup] done. Next: bash slurm/submit_llama.sh check"

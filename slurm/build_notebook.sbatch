#!/bin/bash
#SBATCH --job-name=build-results-notebook
#SBATCH --partition=cpu
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
# About:
#     Builds, executes and renders notebooks/results_all.ipynb (notebooks/build_results_all.py). CPU only.
# Run Instructions:
#     sbatch slurm/build_notebook.sbatch          # from the repo root, after scripts/build_trajectory_table.py
# Generates:
#     notebooks/results_all.ipynb (executed), notebooks/results_all.html, results/summary_all.csv
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "host $(hostname), $(date)"
module load conda/latest
module list 2>&1
conda activate "${CONDA_ENV:-$SLURM_SUBMIT_DIR/conda/envs/ib621}"
which python && python --version
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
python notebooks/build_results_all.py notebooks/results_all.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 notebooks/results_all.ipynb
jupyter nbconvert --to html notebooks/results_all.ipynb
echo "done $(date)"

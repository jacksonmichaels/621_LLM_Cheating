#!/bin/bash
#SBATCH --job-name=build-report
#SBATCH --partition=cpu
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
# About:
#     The 4-page report notebook: rebuilds the RQ2 core results and notebook, then builds, executes and renders
#     notebooks/report.ipynb (every display figure and table in order). CPU only. Overwrites the tracked results.
# Run Instructions:
#     sbatch slurm/build_report.sbatch          # from the repo root
# Generates:
#     results/rq2_core/*, results/report/*, notebooks/{rq2_core,report}.{ipynb,html}
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "host $(hostname), $(date)"
module load conda/latest
module list 2>&1
conda activate "${CONDA_ENV:-$SLURM_SUBMIT_DIR/conda/envs/ib621}"
which python && python --version
python scripts/build_rq2_core.py
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
python notebooks/build_rq2_core.py notebooks/rq2_core.ipynb
cd notebooks
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 rq2_core.ipynb
cd ..
python notebooks/build_report.py notebooks/report.ipynb
cd notebooks
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 report.ipynb
jupyter nbconvert --to html report.ipynb
jupyter nbconvert --to html rq2_core.ipynb
echo "done $(date)"

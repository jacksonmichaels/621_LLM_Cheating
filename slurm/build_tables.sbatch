#!/bin/bash
#SBATCH --job-name=build-traj-table
#SBATCH --partition=cpu
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
# About:
#     Rebuilds results/trajectories_all.csv.gz from every raw .jsonl source (scripts/build_trajectory_table.py).
#     Streams about 6 GB of JSONL on one core; CPU only.
# Run Instructions:
#     sbatch slurm/build_tables.sbatch          # from the repo root
# Generates:
#     results/trajectories_all.csv.gz, results/trajectories_all.sources.json; logs/build-traj-table-<job id>.{out,err}
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "host $(hostname), $(date)"
module load conda/latest
module list 2>&1
conda activate "${CONDA_ENV:-$SLURM_SUBMIT_DIR/conda/envs/ib621}"
which python && python --version
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
python scripts/build_trajectory_table.py
echo "done $(date)"

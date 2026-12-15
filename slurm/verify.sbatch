#!/bin/bash
#SBATCH --job-name=verify-artifact
#SBATCH --partition=cpu
#SBATCH --output=%x-%j.out
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
# About:
#     verify.sh as a Slurm job (CPU only). PYTHON picks the interpreter for its virtual environment.
# Run Instructions (from the repository root):
#     sbatch slurm/verify.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "host $(hostname), $(date), commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
module load conda/latest
module list 2>&1
bash verify.sh
echo "done $(date)"

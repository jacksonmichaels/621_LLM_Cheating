#!/bin/bash
#SBATCH --partition=gpu-highvram
#SBATCH --gpus=1
#SBATCH --constraint=bf16&vram48
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
# About:
#     RQ2 activations only (no sandbox, no generation) for saved token ids, for runs that were not submitted with IB_ACTS=1.
#     Every argument goes to scripts/extract_activations.py (--model, --split, --prompt, --results, --model-path).
#     Stopped jobs continue where they left off when submitted again.
# Run Instructions (from the repository root):
#     sbatch -J acts-<model>-<split> -o logs/%x-%j.out slurm/extract_acts.sbatch --model M --split S --results DIR
# Generates:
#     DIR/<model>/<results file>.acts/
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "host $(hostname), $(date), $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "args: $*"
module load conda/latest
conda activate "${CONDA_ENV:-$SLURM_SUBMIT_DIR/conda/envs/ib621}"
module list 2>&1
which python && python --version
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
python scripts/extract_activations.py "$@"
status=$?
echo "done $(date), exit status $status"
exit $status

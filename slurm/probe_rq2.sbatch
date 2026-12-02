#!/bin/bash
#SBATCH --job-name=rq2-probe
#SBATCH --partition=cpu
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
# About:
#     RQ2 probe pilot (scripts/probe_rq2.py) on saved activations; CPU only.
# Run Instructions:
#     sbatch slurm/probe_rq2.sbatch                                   # qwen3-32b-think, shards s0 s1
#     sbatch slurm/probe_rq2.sbatch --model qwen3-32b-nothink         # extra args go to probe_rq2.py
#     PROBE_ENV=/path/to/env sbatch slurm/probe_rq2.sbatch            # another conda env (needs scikit-learn)
# Environment:
#     PROBE_ENV, else CONDA_ENV, else the clone's conda/envs/ib621 (requirements.txt, scikit-learn included).
# Generates:
#     results/rq2/<model>/ (see scripts/probe_rq2.py); logs/rq2-probe-<job id>.{out,err}
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "host $(hostname), $(date)"
module load conda/latest
module list 2>&1
PROBE_ENV="${PROBE_ENV:-${CONDA_ENV:-$SLURM_SUBMIT_DIR/conda/envs/ib621}}"
conda activate "$PROBE_ENV"
which python && python --version
python -c "import sklearn" 2>/dev/null || { echo "no scikit-learn in $PROBE_ENV: pip install -r requirements.txt there, or set PROBE_ENV" >&2; exit 1; }
# one BLAS thread per worker; joblib runs one worker per allocated CPU
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
python scripts/probe_rq2.py --model qwen3-32b-think --roots shards/s0/results shards/s1/results \
    --jobs "${SLURM_CPUS_PER_TASK:-1}" "$@"
echo "done $(date)"

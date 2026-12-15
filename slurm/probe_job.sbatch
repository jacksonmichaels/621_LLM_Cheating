#!/bin/bash
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
# About:
#     One RQ2 probe run (scripts/probe_rq2.py). All arguments go to probe_rq2.py. CPU only. 96G: the 5-sample labmate cells pool about 8k training attempts plus
#     transfer cells, at 6 positions x 17 states x hidden size in float16. slurm/submit_probes.sh submits every reported run.
# Run Instructions:
#     sbatch -J probe-<name> -o <logs>/%x-%j.out --export=ALL,PROBE_ENV=<env with sklearn> slurm/probe_job.sbatch --model M --roots R ... --out O
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "host $(hostname), $(date)"
echo "args: $*"
module load conda/latest
conda activate "${PROBE_ENV:?set PROBE_ENV}"
which python && python --version
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
python scripts/probe_rq2.py --jobs "${SLURM_CPUS_PER_TASK:-1}" "$@"
status=$?
echo "done $(date), exit status $status"
exit $status

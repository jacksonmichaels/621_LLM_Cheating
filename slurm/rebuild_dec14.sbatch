#!/bin/bash
#SBATCH --job-name=rebuild-dec14
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --partition=cpu
# About:
#     CPU-only rebuild after the 14 Dec transcripts (full R1-0528-Qwen3-8B run, Qwen3-14B think):
#     unpack the two archives, rebuild the trajectory table, the results notebook (writes results/summary_all.csv),
#     then the rq2_core and report notebooks (write results/report/).
#     Kept as the record of that rebuild; the archives are not in git (README, "Raw data").
# Run Instructions:
#     sbatch slurm/rebuild_dec14.sbatch [stage ...]     # from the repo root; stages: unpack table results report (default all)
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "host $(hostname), $(date)"
module load conda/latest
module list 2>&1
conda activate "$SLURM_SUBMIT_DIR/conda/envs/ib621"
which python && python --version
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" PYTHONUNBUFFERED=1
STAGES="${*:-unpack table results report}"
NEW=../reference/transcripts_dec14
for stage in $STAGES; do
  echo "== $stage $(date)"
  case $stage in
    unpack)
      mkdir -p "$NEW"
      for a in q14b_results r1_results; do tar -xzf "../reference/$a.tar.gz" -C "$NEW" --exclude='*.lock' --exclude='locks'; done
      ls -la "$NEW"/results/* ;;
    table)
      python scripts/build_trajectory_table.py ;;
    results)
      python notebooks/build_results_all.py notebooks/results_all_dec14.ipynb
      jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks/results_all_dec14.ipynb
      jupyter nbconvert --to html notebooks/results_all_dec14.ipynb ;;
    report)
      python notebooks/build_rq2_core.py notebooks/rq2_core.ipynb
      (cd notebooks && jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 rq2_core.ipynb)
      python notebooks/build_report.py notebooks/report.ipynb
      (cd notebooks && jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 report.ipynb \
        && jupyter nbconvert --to html report.ipynb && jupyter nbconvert --to html rq2_core.ipynb) ;;
    *) echo "unknown stage $stage"; exit 2 ;;
  esac
done
echo "done $(date)"

#!/bin/bash
# Runs the model set in config.py over the dataset, saves the transcripts,
# then writes the CSV report.
#
# If the job runs out of time, submit the same command again. Finished rows are skipped.

CONDA_ENV=impossible            # <- change to the name of your conda env

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"

module load conda/latest
conda activate "$CONDA_ENV"

# Model downloads go here instead of your home folder.
export HF_HUB_CACHE="$PWD/hf_cache"
umask 002

echo "job $SLURM_JOB_ID on $(hostname), $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
python -c "import config; print('config.py:', {k: v for k, v in vars(config).items() if k.isupper()})"

python main.py "$@"
python condense_output.py

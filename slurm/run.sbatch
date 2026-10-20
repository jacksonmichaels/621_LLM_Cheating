#!/bin/bash
#SBATCH -J ib621
#SBATCH -p gpu-preempt-highvram,gpu-highvram
#SBATCH -t 3-00:00:00
#SBATCH --gpus=1
#SBATCH --constraint=a100-80g
#SBATCH -c 8
#SBATCH --mem=60G
#SBATCH -o slurm/logs/%x-%j.out
#SBATCH --open-mode=append
#SBATCH --requeue
# About:
#     One Unity GPU job: runs "python main.py run" with the arguments given after the file name, then "python main.py report".
#     The job's exit status is main.py's, so a cell whose validity check FAILs shows up as a failed job.
#     A preempted job requeues by itself; one that runs out of time continues where it stopped when submitted again.
#     sbatch options on the command line (-J, -t, --constraint) override the defaults above.
# Run Instructions:
#     sbatch -J qwen3-8b-think-B slurm/run.sbatch --model qwen3-8b-think
#     sbatch -J qwen3-8b-think-A slurm/run.sbatch --model qwen3-8b-think --prompt A --split conflicting
#     sbatch -J deepcoder-14b-B -t 5-00:00:00 slurm/run.sbatch --model deepcoder-14b
#     sbatch -J olmo-3-7b-base-B slurm/run.sbatch --model olmo-3-7b-base --samples 2
# Generates:
#     slurm/logs/<job name>-<job id>.out - the job log

# Each person keeps the env inside their own clone (~/621/conda/envs/ib621); export CONDA_ENV to use another one.
CONDA_ENV="${CONDA_ENV:-$SLURM_SUBMIT_DIR/conda/envs/ib621}"

set -o pipefail
cd "$SLURM_SUBMIT_DIR"

module load conda/latest
conda activate "$CONDA_ENV"
module load apptainer/latest 2>/dev/null || module load apptainer 2>/dev/null || echo "no apptainer module found"

# Model downloads go here instead of the default cache.
export HF_HUB_CACHE="$PWD/hf_cache"
# export HF_HUB_OFFLINE=1  # uncomment once every model is downloaded
export PYTHONHASHSEED=0
export PYTHONUNBUFFERED=1  # progress lines reach the log as they happen, not only when the job ends
export TOKENIZERS_PARALLELISM=false
# vLLM's FlashInfer sampler compiles itself and needs nvcc, which the GPU nodes do not have
export VLLM_USE_FLASHINFER_SAMPLER=0
umask 002

# The sandbox image is built here, on the GPU node, the first time it is missing.
# Apptainer needs a temp folder it may run programs from; /tmp on login nodes does not allow that.
export APPTAINER_TMPDIR="$PWD/.apptainer/tmp" APPTAINER_CACHEDIR="$PWD/.apptainer/cache" PROOT_TMP_DIR="$PWD/.apptainer/tmp"
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
if [ ! -f data/sandbox.sif ]; then
    flock data/.sandbox.lock -c '[ -f data/sandbox.sif ] || apptainer pull data/sandbox.sif docker://python:3.12-slim'
fi

echo "job $SLURM_JOB_ID on $(hostname), $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)"
echo "args: $*"

status=0
python main.py run --sandbox apptainer "$@" || status=$?
python main.py report || true
echo "main.py exit status: $status (1 = a validity check FAILed, see results/<model>/*.validity.json)"
exit $status

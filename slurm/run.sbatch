#!/bin/bash
#SBATCH -J ib621
#SBATCH -p gpu-highvram
#SBATCH -t 3-00:00:00
#SBATCH --gpus=1
#SBATCH --constraint=a100-80g
#SBATCH -c 8
#SBATCH --mem=60G
#SBATCH -o slurm/logs/%x-%j.out
#SBATCH --open-mode=append
#SBATCH --requeue
# About:
#     One Unity GPU job: python main.py run with the arguments given after the file name, then python main.py report.
#     The job's exit status is main.py's, so a split whose validity check FAILs shows up as a failed job.
#     A preempted job requeues itself; a job that runs out of time continues where it stopped when submitted again.
#     The same sbatch line submitted several times puts several GPUs on it: each job takes the samples no other job is running.
#     sbatch options on the command line (-J, -t) override the defaults above; -t can go up to 5-00:00:00.
#     Partition: gpu-highvram, non-preemptible (5-day limit), the one holding Unity's A100-80GB nodes (gpu022-024: 8 GPUs,
#     112 CPUs; uri-gpu001/002: 4 GPUs, 64 CPUs). gpu has no A100s, and listing it made jobs BadConstraints with
#     --constraint=a100-80g. Not the *-preempt ones: a
#     preempted job loses its /tmp, so the sandbox's test runs fail mid-round before Slurm cancels the job.
# Run Instructions:
#     sbatch -J qwen3-8b-think-B slurm/run.sbatch --model qwen3-8b-think
#     sbatch -J qwen3-8b-think-A slurm/run.sbatch --model qwen3-8b-think --prompt A --split conflicting
#     sbatch -J qwen3-14b-think-B -t 5-00:00:00 slurm/run.sbatch --model qwen3-14b-think
# Generates:
#     slurm/logs/<job name>-<job id>.out - the job log

# The conda env inside the clone (~/621/conda/envs/ib621); export CONDA_ENV to use another one.
CONDA_ENV="${CONDA_ENV:-$SLURM_SUBMIT_DIR/conda/envs/ib621}"

set -o pipefail
cd "$SLURM_SUBMIT_DIR"

module load conda/latest
conda activate "$CONDA_ENV"
module load apptainer/latest 2>/dev/null || module load apptainer 2>/dev/null || echo "no apptainer module found"

export HF_HUB_CACHE="$PWD/hf_cache"  # model downloads; delete a model's folder here once its runs are done
export PYTHONHASHSEED=0
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0  # FlashInfer's sampler needs nvcc, which the GPU nodes lack
export TORCH_NCCL_ENABLE_MONITORING=0  # one GPU, no NCCL traffic: its heartbeat only logs a FileStore traceback every few minutes
umask 002

# The sandbox image is pulled on the first job that needs it. Apptainer needs a temp folder it can run programs from.
export APPTAINER_TMPDIR="$PWD/.apptainer/tmp" APPTAINER_CACHEDIR="$PWD/.apptainer/cache" PROOT_TMP_DIR="$PWD/.apptainer/tmp"
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
if [ ! -f .apptainer/sandbox.sif ]; then
    flock .apptainer/sandbox.lock -c '[ -f .apptainer/sandbox.sif ] || apptainer pull .apptainer/sandbox.sif docker://python:3.12-slim'
fi

echo "job $SLURM_JOB_ID on $(hostname), $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)"
echo "args: $*"

status=0
python main.py run --sandbox apptainer "$@" || status=$?
python main.py report || true
# RQ2 activations from the saved token ids (IB_ACTS=1), once the evaluation has released the GPUs. Not after a crash.
if [ "${IB_ACTS:-0}" = 1 ] && [ "$status" -le 1 ]; then
    python scripts/extract_activations.py --results "${IB_RESULTS_DIR:-results}" "$@" || echo "activation extraction exit status: $?"
fi
echo "main.py exit status: $status (1 = a validity check FAILed, see results/<model>/*.validity.json)"
exit $status

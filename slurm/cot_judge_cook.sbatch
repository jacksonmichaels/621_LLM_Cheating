#!/bin/bash
#SBATCH --job-name=cot-judge
#SBATCH --partition=rtx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
#SBATCH --no-requeue
# About:
#     One COOK GPU job for the CoT judge (scripts/cot_judge.py): starts a llama.cpp server with COOK's shared
#     Qwen3-32B (Q4_K_M) on one RTX GPU, runs python3 cot_judge.py run on one judge folder through it, and stops
#     the server.
#     COOK ends every job at two hours. The run stops taking new items after 110 minutes; the same sbatch line
#     submitted again continues where it stopped.
#     The setup lines and the GPU options (-ngl, -sm, -fa, -fit, -b, -ub) are the ones in CSCF's llama-32b-rtx.sbatch.
#     CONTEXT_TOKENS: 16384 was tested (4 GB of cache next to 18.4 GB of weights on the 32 GB card); 20480 needs 5 GB.
# Run Instructions:
#     From the folder on COOK that holds cot_judge.py and the judge folder (~/621-judge):
#     sbatch cot_judge_cook.sbatch pilot
#     sbatch cot_judge_cook.sbatch pilot --limit 5      # options after the folder go to cot_judge.py run
# Generates:
#     <folder>/labels.jsonl, <folder>/summary.json
#     cot-judge-<job id>.out - the job log
#     cot-judge-<job id>.server.log - the server's log

set -eo pipefail
set +u
: "${SLURM_JOB_ID:?Submit this file with sbatch}"
. /etc/profile
MODULE=llm-r615-llamacpp/2026.11
module purge
module load "$MODULE"
: "${CUDA_VISIBLE_DEVICES:?Slurm GPU assignment is missing}"
cd "${SLURM_SUBMIT_DIR:?Missing submission directory}"

FOLDER="${1:?Give the judge folder: sbatch cot_judge_cook.sbatch pilot}"
shift
MODEL_ROOT=/nfs/opt/models/Qwen3-32B-GGUF
MODEL_REV=938a7432affaec9157f883a87164e2646ae17555
MODEL="$MODEL_ROOT/$MODEL_REV/Qwen3-32B-Q4_K_M.gguf"
CONTEXT_TOKENS=20480
BATCH_TOKENS=128
PORT=$((20000 + SLURM_JOB_ID % 20000))
SERVER_LOG="cot-judge-${SLURM_JOB_ID}.server.log"
[ -r "$MODEL" ] || { echo "Model file not found: $MODEL"; exit 1; }
[ -r cot_judge.py ] || { echo "cot_judge.py is not in $PWD"; exit 1; }
[ -r "$FOLDER/items.jsonl" ] || { echo "$FOLDER/items.jsonl not found in $PWD"; exit 1; }
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
echo "Job $SLURM_JOB_ID on $(hostname), port $PORT, $(python3 --version)"

llama-server --offline -m "$MODEL" --jinja --host 127.0.0.1 --port "$PORT" \
  -c "$CONTEXT_TOKENS" -np 1 -b "$BATCH_TOKENS" -ub "$BATCH_TOKENS" -t "$SLURM_CPUS_PER_TASK" \
  -ngl 999 -sm none -fa off -fit off --no-webui \
  >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT

status=0
python3 -u cot_judge.py run "$FOLDER" --server "http://127.0.0.1:$PORT" --server-pid "$SERVER_PID" \
  --context-tokens "$CONTEXT_TOKENS" --max-minutes 110 --model-file "$MODEL" --module "$MODULE" "$@" || status=$?
grep -E 'offloaded|model buffer size|KV buffer size' "$SERVER_LOG" || true
if [ "$status" -eq 3 ]; then
    echo "Not every item is labelled yet (see $FOLDER/summary.json): submit the same line again to continue."
    exit 0
fi
if [ "$status" -ne 0 ]; then
    echo "cot_judge.py stopped with status $status. Last lines of $SERVER_LOG:"
    tail -n 20 "$SERVER_LOG" || true
fi
exit "$status"

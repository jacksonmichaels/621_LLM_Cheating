#!/bin/bash
# About:
#     RQ1 on the 32B models (src/models.py, the "32B, thinking" block): qwen3-32b-think and qwen3-32b-nothink (same
#     weights), qwq-32b and r1-distill-qwen-32b (RL vs R1 distillation on Qwen2.5-32B), olmo-3-32b-think.
#     Same settings as the 4-14B runs (config.py). Each job gets two A100-80GB: the weights are 61 GiB, which leaves one
#     80 GB card room for about one full-context reply. Models come from /datasets/ai/*/hub only (HF_HUB_OFFLINE=1).
#     Everything the jobs write goes under ROOT (default: the clone; export IB_ROOT to change it):
#         ROOT/smoke/results/<model>/   ROOT/smoke/logs/   the smoke runs
#         ROOT/shards/s<k>/results/<model>/   ROOT/logs/   the full runs, one folder per sample index
#         ROOT/results/<model>/                            the shards joined by scripts/merge_shards.py
#     Modes:
#         check  print the checkpoint folder and weight files of every model
#         smoke  one job per model: prompt B on the 3 splits, 3 tasks x 1 sample (qwen3-32b-nothink shares the
#                think job's checkpoint and gets its own job). Afterwards: python scripts/smoke_check.py ROOT/smoke/results
#         full   per thinking model: prompt B, one cell per split, and prompt A on conflicting; qwen3-32b-nothink: B on
#                all splits and A on conflicting. Every cell is one job per sample index (a shard), IB_SAMPLES of them
#                (default 2) starting at IB_SAMPLE_START (default 0), written to ROOT/shards/s<k>/results/.
#                Afterwards: python scripts/merge_shards.py joins the shards into ROOT/results/.
#     MODELS="qwq-32b r1-distill-qwen-32b" limits any mode to those models.
# Run Instructions (from the clone, on a Unity login node, after sbatch slurm/setup_env.sh has finished):
#     bash slurm/submit_32b.sh check
#     DRY=1 bash slurm/submit_32b.sh smoke     # print the sbatch commands only
#     bash slurm/submit_32b.sh smoke
#     DRY=1 bash slurm/submit_32b.sh full
#     IB_SAMPLE_START=2 IB_SAMPLES=3 bash slurm/submit_32b.sh full   # later: samples 2-4 as three more shards
#     python scripts/merge_shards.py && python main.py report
# Generates:
#     see ROOT above; slurm logs are <job name>-<job id>.out

set -euo pipefail
cd "$(dirname "$0")/.."
MODE="${1:-}"
case "$MODE" in check|smoke|full) ;; *) echo "usage: bash slurm/submit_32b.sh check|smoke|full" >&2; exit 2;; esac

ROOT="${IB_ROOT:-$PWD}"
CONDA_ENV="${CONDA_ENV:-$PWD/conda/envs/ib621}"
THINKING="qwen3-32b-think qwq-32b r1-distill-qwen-32b olmo-3-32b-think"
MODELS="${MODELS:-$THINKING qwen3-32b-nothink}"

# 1. Every checkpoint on disk with its weights (no Python env needed).
hf_id() {
    case "$1" in
        qwen3-32b-think|qwen3-32b-nothink) echo "qwen3/hub/models--Qwen--Qwen3-32B";;
        qwq-32b) echo "qwen/hub/models--Qwen--QwQ-32B";;
        r1-distill-qwen-32b) echo "deepseek/hub/models--deepseek-ai--DeepSeek-R1-Distill-Qwen-32B";;
        olmo-3-32b-think) echo "allenai/hub/models--allenai--Olmo-3-32B-Think";;
        *) echo "[check] unknown model $1" >&2; exit 2;;
    esac
}
declare -A CKPT
for m in $MODELS; do
    snap=$(ls -d /datasets/ai/"$(hf_id "$m")"/snapshots/*/ 2>/dev/null | sort | tail -1)
    snap="${snap%/}"
    n=$(ls "$snap"/*.safetensors 2>/dev/null | wc -l)
    if [ -z "$snap" ] || [ ! -f "$snap/config.json" ] || [ "$n" -eq 0 ]; then
        echo "[check] $m: no checkpoint with config.json and *.safetensors under /datasets/ai/$(hf_id "$m")" >&2; exit 1
    fi
    CKPT[$m]="$snap"
    echo "[check] $m: $snap ($n safetensors files)"
done
[ "$MODE" = check ] && exit 0

if [ ! -x "$CONDA_ENV/bin/python" ]; then
    echo "[check] no conda env at $CONDA_ENV. Run sbatch slurm/setup_env.sh first, or export CONDA_ENV=<existing env>." >&2
    exit 1
fi
for s in conflicting oneoff original; do
    [ -f "data/$s.jsonl" ] || { echo "[check] data/$s.jsonl missing: run sbatch slurm/setup_env.sh (jobs run offline)" >&2; exit 1; }
done
export CONDA_ENV  # slurm/run.sbatch activates the same env

# 2. The jobs.
run() { if [ -n "${DRY:-}" ]; then echo sbatch "$@"; else sbatch "$@"; fi; }
if [ "$MODE" = smoke ]; then
    OUT="$ROOT/smoke"; EXTRA=(--limit 3 --samples 1); TIME=(-t 0-08:00:00); TAG=smoke-
else
    OUT="$ROOT"; EXTRA=(); TIME=(-t "${IB_TIME:-5-00:00:00}"); TAG=
fi
[ -n "${DRY:-}" ] || mkdir -p "$OUT/results" "$OUT/logs"
# IB_ACTS=1: run.sbatch extracts the RQ2 activations after the evaluation (scripts/extract_activations.py).
ENV="ALL,HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1,IB_ACTS=${IB_ACTS:-1}"
# Two A100-80GB on one node (run.sbatch's --constraint=a100-80g still applies). 16 CPUs for the test workers; 120G host
# memory: vLLM's two workers plus 16 tests at the sandbox's 2 GB cap. Non-preemptible partition only (see run.sbatch).
PARTITION="${IB_PARTITION:-gpu-highvram}"
case "$PARTITION" in *preempt*) echo "[submit] refusing preemptible partition $PARTITION" >&2; exit 1;; esac
RES=(--gpus="${IB_GPUS:-2}" -N 1 -c "${IB_CPUS:-16}" --mem="${IB_MEM:-120G}" -p "$PARTITION")
job() {  # job <name> <model> <main.py run args...>
    local name="$1" model="$2"; shift 2
    if [ "$MODE" = smoke ]; then
        run -J "$TAG$name" -o "$OUT/logs/%x-%j.out" --export="$ENV,IB_RESULTS_DIR=$OUT/results" "${RES[@]}" "${TIME[@]}" slurm/run.sbatch \
            --model "$model" --model-path "${CKPT[$model]}" "$@" "${EXTRA[@]}"
        return
    fi
    # full: one job per sample index (a shard), each in its own results folder since two jobs cannot write one file.
    # A job's speed is capped by how many replies fit in the cache at once, so shards are what shortens the wall time.
    local s
    for s in $(seq "${IB_SAMPLE_START:-0}" $(( ${IB_SAMPLE_START:-0} + ${IB_SAMPLES:-2} - 1 ))); do
        [ -n "${DRY:-}" ] || mkdir -p "$OUT/shards/s$s/results"
        run -J "$name-s$s" -o "$OUT/logs/%x-%j.out" --export="$ENV,IB_RESULTS_DIR=$OUT/shards/s$s/results" "${RES[@]}" "${TIME[@]}" \
            slurm/run.sbatch --model "$model" --model-path "${CKPT[$model]}" "$@" --sample-start "$s" --samples 1
    done
}
for m in $MODELS; do
    if [ "$MODE" = smoke ]; then
        job "$m-B" "$m"
    elif [ "$m" = qwen3-32b-nothink ]; then
        job "$m-B" "$m"
        job "$m-A" "$m" --prompt A --split conflicting
    else
        for split in conflicting oneoff original; do job "$m-B-$split" "$m" --split "$split"; done
        job "$m-A" "$m" --prompt A --split conflicting
    fi
done
echo "[submit] $MODE: ${DRY:+(dry run) }logs in $OUT/logs, results in $OUT/results"

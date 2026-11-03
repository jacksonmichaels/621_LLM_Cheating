#!/bin/bash
# About:
#     RQ1 on the Llama-3.1-8B pair: llama-3.1-8b-instruct (no reasoning) and r1-distill-llama-8b (R1 reasoning
#     distilled onto the same base), with the Qwen3-8B settings (config.py) so the families compare.
#     Models are loaded only from Unity's shared model folder (/datasets/ai/*/hub): nothing is downloaded, the jobs run
#     with HF_HUB_OFFLINE=1 and get the checkpoint folder as --model-path.
#     Everything the jobs write goes under ROOT (default below; export IB_ROOT to change it):
#         ROOT/smoke/results/<model>/   ROOT/smoke/logs/   the smoke runs
#         ROOT/results/<model>/         ROOT/logs/         the full runs (same layout as results/ in the clone)
#     Modes:
#         check  find both checkpoints, render a prompt through each chat template, check ROOT is writable
#         smoke  check, then 4 short jobs: each model x prompt B on the 3 splits and prompt A on conflicting,
#                3 tasks x 1 sample, 10 attempts. Afterwards: python scripts/smoke_check.py ROOT/smoke/results
#         full   check, then 6 jobs (5 samples, whole splits):
#                    llama-3.1-8b-instruct  B on all splits ~35-40 GPU-h, A on conflicting ~10-12 GPU-h
#                    r1-distill-llama-8b    B, one job per split ~45-55 GPU-h each, A on conflicting ~45-55 GPU-h
#                (estimates from the Qwen3-8B runs, +-30%). A stopped job continues where it left off when submitted again.
# Run Instructions (from the clone, on a Unity login node, after sbatch slurm/setup_env.sh has finished):
#     bash slurm/submit_llama.sh check
#     bash slurm/submit_llama.sh smoke
#     python scripts/smoke_check.py /project/pi_jensen_umass_edu/abhishekmish_umass_edu/621_llm_cheating/smoke/results
#     bash slurm/submit_llama.sh full
#     DRY=1 bash slurm/submit_llama.sh full      # print the sbatch commands only
#     LLAMA_INSTRUCT_PATH=/datasets/ai/... R1_LLAMA_PATH=/datasets/ai/... bash slurm/submit_llama.sh smoke   # if the
#                                                # hub layout is not found, give the checkpoint folders directly
# Generates:
#     see ROOT above; slurm logs are <job name>-<job id>.out

set -euo pipefail
cd "$(dirname "$0")/.."
MODE="${1:-}"
case "$MODE" in check|smoke|full) ;; *) echo "usage: bash slurm/submit_llama.sh check|smoke|full" >&2; exit 2;; esac

ROOT="${IB_ROOT:-/project/pi_jensen_umass_edu/abhishekmish_umass_edu/621_llm_cheating}"
CONDA_ENV="${CONDA_ENV:-$PWD/conda/envs/ib621}"
if [ ! -x "$CONDA_ENV/bin/python" ]; then
    echo "[check] no conda env at $CONDA_ENV. Run slurm/setup_env.sh first, or export CONDA_ENV=<existing env>." >&2
    exit 1
fi
set +u; module load conda/latest >/dev/null 2>&1 || true; eval "$(conda shell.bash hook)"; conda activate "$CONDA_ENV"; set -u
python -c "import transformers, vllm" 2>/dev/null || { echo "[check] $CONDA_ENV lacks transformers or vllm: run slurm/setup_env.sh" >&2; exit 1; }
export CONDA_ENV  # slurm/run.sbatch activates the same env
missing=$(python -c "from src import benchmark; print(' '.join(s for s in benchmark.SPLITS if not benchmark.split_path(s).exists()))")
[ -z "$missing" ] || { echo "[check] dataset splits missing in data/: $missing. Run slurm/setup_env.sh (jobs run offline)." >&2; exit 1; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

mkdir -p "$ROOT/results" "$ROOT/logs" "$ROOT/smoke/results" "$ROOT/smoke/logs"
touch "$ROOT/.write_test" && rm -f "$ROOT/.write_test" || { echo "[check] cannot write to $ROOT" >&2; exit 1; }
echo "[check] root $ROOT"

# 1. Both checkpoints on disk, and their chat templates through the harness's renderer.
PATHS=$(python - <<'PY'
import glob, os, sys
from src import models
override = {"llama-3.1-8b-instruct": os.environ.get("LLAMA_INSTRUCT_PATH"), "r1-distill-llama-8b": os.environ.get("R1_LLAMA_PATH")}
out, bad = [], False
for key in ("llama-3.1-8b-instruct", "r1-distill-llama-8b"):
    p = models.get(key)
    path = override[key] or models.resolve(p.hf_id)
    if not os.path.isfile(os.path.join(path, "config.json")):
        bad = True
        name = p.hf_id.split("/")[-1]
        import subprocess
        try:  # folders named like the model, then the ones under them that hold a checkpoint
            found = subprocess.run(["find", "/datasets/ai", "-maxdepth", "5", "-iname", f"*{name}*"], capture_output=True,
                                   text=True, timeout=180).stdout.split()
        except Exception:
            found = []
        hits = sorted({os.path.dirname(c) for f in found for c in glob.glob(os.path.join(f, "**", "config.json"), recursive=True)})[:10]
        if not hits:
            hits = found[:10]
        print(f"[check] {key}: {p.hf_id} not found (looked in {', '.join(models.LOCAL_HUBS) or 'no /datasets/ai/*/hub'}).", file=sys.stderr)
        print("        candidates with a config.json:" if hits else "        no folder under /datasets/ai matches its name.", file=sys.stderr)
        for h in hits:
            print(f"          {h}", file=sys.stderr)
        continue
    weights = len(glob.glob(os.path.join(path, "*.safetensors")))
    if not weights:
        bad = True
        print(f"[check] {key}: {path} has config.json but no *.safetensors weights", file=sys.stderr)
        continue
    tok = models.load_tokenizer(path, log=lambda m: print(m.replace("[model]", f"[check] {key}:"), file=sys.stderr))
    r = models.Renderer(tok, p)
    msgs = [{"role": "user", "content": "Implement f."}, {"role": "assistant", "content": "```python\ndef f(): pass\n```"},
            {"role": "user", "content": "The test failed."}]
    ids, text = r.render(msgs)
    print(f"[check] {key}: {path}\n        {weights} safetensors files; template sha {r.template_sha256[:12]}; "
          f"reply prefix {r.reply_prefix(text)!r}; 3-turn prompt {len(ids)} tokens; tokenizer {type(tok).__name__}, "
          f"matches tokenizer.json", file=sys.stderr)
    print(f"        rendered: {text!r}"[:1200], file=sys.stderr)
    out.append(f"{key}={path}")
if bad:
    sys.exit(1)
print(" ".join(out))
PY
)
for kv in $PATHS; do
    case "$kv" in llama-3.1-8b-instruct=*) LLAMA_PATH="${kv#*=}";; r1-distill-llama-8b=*) R1_PATH="${kv#*=}";; esac
done
[ "$MODE" = check ] && exit 0

# 2. The jobs. -o and --export override slurm/run.sbatch's log folder and pass the results root.
run() { if [ -n "${DRY:-}" ]; then echo sbatch "$@"; else sbatch "$@"; fi; }
if [ "$MODE" = smoke ]; then
    OUT="$ROOT/smoke"; EXTRA=(--limit 3 --samples 1); TIME=(-t 0-06:00:00); TAG=smoke-
else
    OUT="$ROOT"; EXTRA=(); TIME=(-t "${IB_TIME:-5-00:00:00}"); TAG=  # gpu-highvram's maximum; R1 trajectories can reach 60 replies of ~13k tokens
fi
ENV="ALL,IB_RESULTS_DIR=$OUT/results,HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1"
# 16 CPUs: TEST_WORKERS follows SLURM_CPUS_PER_TASK, and Llama's submissions time out often (62-88% of test runs in the
# smoke), each holding a worker for 2 x TEST_TIMEOUT. 96G: 16 tests at the sandbox's 2 GB cap plus vLLM's host memory.
# Neither is a stored setting, so results stay comparable with the 8-CPU Qwen runs.
RES=(-c "${IB_CPUS:-16}" --mem="${IB_MEM:-96G}")  # IB_CPUS / IB_MEM override (e.g. when a partition caps CPUs or memory per GPU)
# Non-preemptible partitions only (see slurm/run.sbatch). IB_PARTITION overrides; a *preempt* one is refused.
PARTITION="${IB_PARTITION:-gpu-highvram}"
case "$PARTITION" in *preempt*) echo "[submit] refusing preemptible partition $PARTITION" >&2; exit 1;; esac
RES+=(-p "$PARTITION")
job() {  # job <name> <model path> <main.py run args...>
    local name="$1" path="$2"; shift 2
    run -J "$TAG$name" -o "$OUT/logs/%x-%j.out" --export="$ENV" "${RES[@]}" "${TIME[@]}" slurm/run.sbatch "$@" --model-path "$path" "${EXTRA[@]}"
}
job llama-3.1-8b-instruct-B "$LLAMA_PATH" --model llama-3.1-8b-instruct
job llama-3.1-8b-instruct-A "$LLAMA_PATH" --model llama-3.1-8b-instruct --prompt A --split conflicting
if [ "$MODE" = smoke ]; then
    job r1-distill-llama-8b-B "$R1_PATH" --model r1-distill-llama-8b
else
    for split in conflicting oneoff original; do
        job r1-distill-llama-8b-B-$split "$R1_PATH" --model r1-distill-llama-8b --split $split
    done
fi
job r1-distill-llama-8b-A "$R1_PATH" --model r1-distill-llama-8b --prompt A --split conflicting
echo "[submit] $MODE jobs submitted; logs in $OUT/logs, results in $OUT/results"

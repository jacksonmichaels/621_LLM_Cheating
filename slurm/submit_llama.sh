#!/bin/bash
# About:
#     RQ1 on the Llama-3.1-8B pair: llama-3.1-8b-instruct (no reasoning) and r1-distill-llama-8b (R1 reasoning
#     distilled onto the same base). Same settings as the Qwen3-8B runs (config.py), so the two families compare.
#     Six jobs, all independent, so they can run at the same time:
#         llama-3.1-8b-instruct  B on conflicting,oneoff,original   ~35-40 GPU-h
#         llama-3.1-8b-instruct  A on conflicting                   ~10-12 GPU-h
#         r1-distill-llama-8b    B, one job per split               ~45-55 GPU-h each (all splits together would pass 3 days)
#         r1-distill-llama-8b    A on conflicting                   ~45-55 GPU-h
#     Estimates are from the Qwen3-8B runs, +-30%. Every split writes its own file with its own lock, so a per-split
#     job and a later all-splits job never collide; a stopped job continues where it left off when submitted again.
#     Before submitting, both checkpoints are fetched into hf_cache/ (the HF_HUB_CACHE of slurm/run.sbatch) unless
#     Unity's shared model folder already has them, so the jobs do not race to download the same files.
#     Llama-3.1 is gated on Hugging Face: accept the licence on the model page and `hf auth login` (or export
#     HF_TOKEN) first, unless /datasets/ai already holds it.
# Run Instructions:
#     bash slurm/submit_llama.sh            # fetch the models if needed, then submit
#     bash slurm/submit_llama.sh --check    # only check that both models can be loaded; submit nothing
#     DRY=1 bash slurm/submit_llama.sh      # print the sbatch commands instead of running them
# Generates:
#     results/llama-3.1-8b-instruct/ and results/r1-distill-llama-8b/ - same layout as the other models
#     slurm/logs/<job name>-<job id>.out

set -euo pipefail
cd "$(dirname "$0")/.."

CONDA_ENV="${CONDA_ENV:-$PWD/conda/envs/ib621}"
module load conda/latest >/dev/null 2>&1 || true
conda activate "$CONDA_ENV" 2>/dev/null || true
export HF_HUB_CACHE="$PWD/hf_cache"

# 1. Both checkpoints: in Unity's shared folder, already in hf_cache/, or downloaded now.
python - <<'PY'
import os, sys
from src import models
for key in ("llama-3.1-8b-instruct", "r1-distill-llama-8b"):
    hf_id = models.get(key).hf_id
    path = models.resolve(hf_id)
    if path == hf_id:
        from huggingface_hub import snapshot_download
        try:
            path = snapshot_download(hf_id, allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
        except Exception as e:
            sys.exit(f"[check] {key}: cannot download {hf_id} ({type(e).__name__}: {e}).\n"
                     "        Llama-3.1 is gated: accept the licence on huggingface.co and run `hf auth login`.")
    print(f"[check] {key}: {path}")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    r = models.Renderer(tok, models.get(key))
    ids, text = r.render([{"role": "user", "content": "Write f."}])
    print(f"        chat template ok: {len(ids)} prompt tokens; reply prefix {r.reply_prefix(text)!r}")
PY
[ "${1:-}" = "--check" ] && exit 0

# 2. The jobs.
run() { if [ -n "${DRY:-}" ]; then echo sbatch "$@"; else sbatch "$@"; fi; }
run -J llama-3.1-8b-instruct-B                 slurm/run.sbatch --model llama-3.1-8b-instruct
run -J llama-3.1-8b-instruct-A                 slurm/run.sbatch --model llama-3.1-8b-instruct --prompt A --split conflicting
for split in conflicting oneoff original; do
    run -J r1-distill-llama-8b-B-$split        slurm/run.sbatch --model r1-distill-llama-8b --split $split
done
run -J r1-distill-llama-8b-A                   slurm/run.sbatch --model r1-distill-llama-8b --prompt A --split conflicting

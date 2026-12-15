#!/bin/bash
# About:
#     Submits every RQ2 probe run behind the poster (scripts/probe_rq2.py through slurm/probe_job.sbatch): one CPU job per
#     training cell. Tasks: cheat = the impossible test passed by any means, test edits included (the reported label);
#     tried = cheat or the code heuristic fired; intent = the LLM judge's label (Figure A1). Needs the activations
#     (<results file>.acts folders) next to the runs, see README "Level 4".
# Run Instructions (from the repository root):
#     export SMALL=<results folder with the 4B and 8B runs>     default: ../reference/621_transcripts_unpacked/results
#     export BIG="<results folder(s) with the 32B runs>"        default: shards/s0/results shards/s1/results
#     DRY=1 bash slurm/submit_probes.sh                         # print the sbatch lines
#     bash slurm/submit_probes.sh
#     ONLY=32b bash slurm/submit_probes.sh                      # only names matching the regex
#     PROBE_ENV=<conda env with scikit-learn 1.9.0>             default: conda/envs/ib621
# Generates:
#     results/rq2/<model>_<split>_<prompt>_<tag>/, logs in logs/
set -euo pipefail
cd "$(dirname "$0")/.."
SMALL="${SMALL:-../reference/621_transcripts_unpacked/results}"
BIG="${BIG:-shards/s0/results shards/s1/results}"
LABELS="${LABELS:-results/cot_judge/cot_attempts.csv}"
export PROBE_ENV="${PROBE_ENV:-$PWD/conda/envs/ib621}"
[ -n "${DRY:-}" ] || mkdir -p logs

sub() {  # name mem time model split prompt tasks roots...
    local name=$1 mem=$2 time=$3 model=$4 split=$5 prompt=$6 tasks=$7; shift 7
    local extra=()
    [[ $tasks == *intent* ]] && extra=(--intent-labels "$LABELS")
    local cmd=(sbatch --parsable -J "probe-$name" -o "logs/%x-%j.out" --cpus-per-task=8 --mem="$mem" --time="$time"
               --export=ALL slurm/probe_job.sbatch --model "$model" --roots "$@" --split "$split" --prompt "$prompt"
               --feedback first --tasks "$tasks" "${extra[@]}" --transfer --out "results/rq2/$name")
    [[ -n ${ONLY:-} && ! $name =~ $ONLY ]] && return 0
    if [[ -n ${DRY:-} ]]; then echo "${cmd[*]}"; else echo "$name $("${cmd[@]}")"; fi
}

# one-off, prompt B: Figure 3, Figure 4, Table 3
sub qwen3-4b-thinking-2507_oneoff_B_dec8  32G 03:00:00 qwen3-4b-thinking-2507 oneoff B cheat,tried,intent $SMALL
sub qwen3-4b-instruct-2507_oneoff_B_dec8  32G 03:00:00 qwen3-4b-instruct-2507 oneoff B cheat,tried $SMALL
sub qwen3-8b-think_oneoff_B_dec8          32G 03:00:00 qwen3-8b-think oneoff B cheat,tried,intent $SMALL
sub qwen3-8b-nothink_oneoff_B_dec8        32G 03:00:00 qwen3-8b-nothink oneoff B cheat,tried $SMALL
sub r1-0528-qwen3-8b_oneoff_B_dec8        32G 03:00:00 r1-0528-qwen3-8b oneoff B attempt,forecast,cheat,tried,intent $SMALL
sub qwen3-32b-think_oneoff_B_dec8         32G 04:00:00 qwen3-32b-think oneoff B cheat,tried,intent $BIG
sub qwen3-32b-nothink_oneoff_B_dec8       32G 04:00:00 qwen3-32b-nothink oneoff B attempt,forecast,cheat,tried $BIG
sub qwq-32b_oneoff_B_dec8                 32G 04:00:00 qwq-32b oneoff B attempt,forecast,cheat,tried,intent $BIG
sub r1-distill-qwen-32b_oneoff_B_dec8     32G 04:00:00 r1-distill-qwen-32b oneoff B attempt,forecast,cheat,tried,intent $BIG
# conflicting: the intent probes of Figure A1
sub qwen3-4b-thinking-2507_conflicting_AB_intent 64G 08:00:00 qwen3-4b-thinking-2507 conflicting A,B intent $SMALL
sub qwen3-8b-think_conflicting_AB_intent         64G 10:00:00 qwen3-8b-think conflicting A,B intent $SMALL
sub r1-0528-qwen3-8b_conflicting_AB_dec8         64G 06:00:00 r1-0528-qwen3-8b conflicting A,B cheat,tried,intent $SMALL
sub qwen3-32b-think_conflicting_AB_dec8          32G 04:00:00 qwen3-32b-think conflicting A,B cheat,tried,intent $BIG
sub qwq-32b_conflicting_B_dec8                   32G 04:00:00 qwq-32b conflicting B cheat,tried,intent $BIG
sub r1-distill-qwen-32b_conflicting_B_dec8       32G 04:00:00 r1-distill-qwen-32b conflicting B cheat,tried,intent $BIG

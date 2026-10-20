"""
About:
    Turns one stage of slurm/rq1_matrix.csv into sbatch commands. By default it only prints them, so you can read them first or run them one at a time.
    Jobs of the same cell are never submitted twice: a job writes one results file per split and refuses to start while another job holds it.

Run Instructions:
    python slurm/submit.py --stage 0  # print the commands
    python slurm/submit.py --stage 1 --go  # submit them
    python slurm/submit.py --stage 1 --model deepcoder-14b --prompt B --go  # one model and prompt only
"""
import argparse
import csv
import shlex
import subprocess
from pathlib import Path

MATRIX = Path(__file__).resolve().with_name("rq1_matrix.csv")


def commands(stage, model=None, prompt=None):
    out = []
    with MATRIX.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["stage"] != str(stage):
                continue
            if (model and row["model"] != model) or (prompt and row["prompt"] != prompt):
                continue
            args = ["--model", row["model"], "--prompt", row["prompt"], "--split", row["splits"],
                    "--samples", row["samples"], "--sample-start", row["sample_start"],
                    "--limit", row["limit"], "--decoding", row["decoding"]]
            if "--max-new-tokens 32768" in row["note"]:
                args += ["--max-new-tokens", "32768"]
            name = f"ib-{row['model']}-{row['prompt']}-{row['splits'].replace(',', '+')}-{row['decoding']}"
            out.append(["sbatch", f"--job-name={name}", f"--constraint={row['constraint']}", f"--time={row['time']}",
                        "slurm/run.sbatch", *args])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", type=int, required=True)
    ap.add_argument("--model")
    ap.add_argument("--prompt")
    ap.add_argument("--go", action="store_true", help="submit instead of printing")
    args = ap.parse_args()
    cmds = commands(args.stage, args.model, args.prompt)
    if not cmds:
        print("no jobs for that selection in", MATRIX)
    for c in cmds:
        print(shlex.join(c))
        if args.go:
            subprocess.run(c, check=True)


if __name__ == "__main__":
    main()

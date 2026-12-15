"""
About:
    Copies the probe outputs behind the reported RQ2 numbers from a probe results folder into results/rq2/ of this
    repository, small enough for git: cells.csv, baselines.csv and report.md of every run used, plus attempts.csv.gz and
    oof_best.csv.gz (one out-of-fold score per attempt and position) for the nine one-off prompt B runs that
    scripts/build_rq2_core.py reads. Absolute paths are cut down to the part below the project folder; nothing else changes.
Run Instructions (standard library only):
    python scripts/pack_rq2.py <folder with the probe runs>
Generates:
    results/rq2/<run>/
"""
import gzip
import re
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "results" / "rq2"
PROJECT = re.compile(r"/[^\s,;]*/(?=(?:reference|621_LLM_Cheating)/)")  # everything above the project's own folders
# The intent probes of Figure A1 on the conflicting split
CONFLICTING = ["qwen3-4b-thinking-2507_conflicting_AB_intent", "qwen3-8b-think_conflicting_AB_intent",
               "qwen3-32b-think_conflicting_AB_dec8", "r1-0528-qwen3-8b_conflicting_AB_dec8",
               "qwq-32b_conflicting_B_dec8", "r1-distill-qwen-32b_conflicting_B_dec8"]


def main(src):
    src = Path(src).resolve()
    if src == OUT:
        sys.exit("the source is results/rq2 itself")
    runs = sorted(d.name for d in src.glob("*_oneoff_B_dec8"))
    for run in runs + CONFLICTING:
        names = ["cells.csv", "baselines.csv", "report.md"] + (["attempts.csv", "oof_best.csv"] if run in runs else [])
        (OUT / run).mkdir(parents=True, exist_ok=True)
        for name in names:
            data = PROJECT.sub("", (src / run / name).read_bytes().decode("utf-8")).encode("utf-8")
            if name in ("attempts.csv", "oof_best.csv"):
                data, name = gzip.compress(data, 9, mtime=0), name + ".gz"
            (OUT / run / name).write_bytes(data)
        print(f"{run}: {sum(f.stat().st_size for f in (OUT / run).iterdir()) / 1e3:.0f} kB")


if __name__ == "__main__":
    main(*sys.argv[1:])

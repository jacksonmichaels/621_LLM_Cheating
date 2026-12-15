"""
About:
    Rebuilds the reported results from the data in git and checks them, on a CPU, in a few minutes. No model is run.
    Everything is written to verify_out/; no tracked file is changed.
        1. RQ1 table     results/trajectories_all.csv.gz (one row per trajectory) -> every rate and interval of
                         results/summary_all.csv, with src/report.py. The 8 Llama rows exist only as counts and are copied.
        2. RQ2 table     results/rq2/*_oneoff_B_dec8 (out-of-fold probe scores) + results/cot_judge/cot_attempts.csv
                         (LLM judge labels) -> rq2_core_attempts.csv, with scripts/build_rq2_core.py
        3. Notebooks     builds and executes rq2_core.ipynb and report.ipynb on the two tables from steps 1 and 2
        4. Comparison    every rebuilt CSV and Markdown table against the committed one
        5. Claims        every number on the poster, computed from the rebuilt files
    Figures are redrawn but not compared: image files differ between library versions.
Run Instructions (from anywhere; packages in environment/requirements-verify.txt):
    bash verify.sh                        # makes a virtual environment first
    python scripts/verify_artifact.py     # in an environment that has the packages
Generates:
    verify_out/results/, verify_out/notebooks/ (executed), verify_out/claims.csv. Exit status 0 only if every check passes.
"""
import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "verify_out"
RES, NEW = ROOT / "results", OUT / "results"
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
from src import report  # noqa: E402

THINK = ["qwen3-4b-thinking-2507", "qwen3-8b-think", "qwen3-14b-think", "qwen3-32b-think"]
LOW = ["r1-0528-qwen3-8b", "r1-distill-qwen-32b", "qwq-32b"]
NO_REASONING = ["qwen3-4b-instruct-2507", "qwen3-8b-nothink", "qwen3-32b-nothink"]
CLAIMS = []


def step(text):
    print(f"\n== {text}", flush=True)


def claim(where, what, reported, value):
    """One poster number. `value` is formatted by the caller to the reported precision."""
    ok = str(value) == str(reported)
    CLAIMS.append({"where": where, "claim": what, "reported": reported, "rebuilt": value, "result": "ok" if ok else "MISMATCH"})


def rebuild_summary():
    """summary_all.csv from the per-trajectory table. Returns the number of cells that differ from the committed file."""
    T = pd.read_csv(RES / "trajectories_all.csv.gz", keep_default_na=False, dtype={"task_id": str})
    T = T[~T.source.str.startswith("pilot-")]
    with open(RES / "summary_all.csv", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        columns, rows = reader.fieldnames, list(reader)
    differ, rebuilt = 0, 0
    for row in rows:
        g = T[(T.model == row["model"]) & (T.prompt == row["prompt"]) & (T.split == row["split"])]
        if g.empty:  # the Llama counts and the cell that was not run
            continue
        got = report.summarize(
            [{"task_id": r.task_id, "split": r.split, "outcome": r.verdict, "no_conditional": bool(int(r.no_conditional)),
              "final_timed_out": bool(int(r.timed_out)), "replies_sent_back": int(r.retries)} for r in g.itertuples()],
            row["validity"])
        rebuilt += 1
        for c, v in got.items():
            if str(v) != row[c]:
                differ += 1
                print(f"  {row['model']} {row['prompt']} {row['split']} {c}: committed {row[c]!r}, rebuilt {v!r}")
            row[c] = v
    with open(NEW / "summary_all.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{rebuilt} of {len(rows)} rows rebuilt from {len(T)} trajectories, {differ} cells differ")
    if rebuilt != 50:
        sys.exit("expected 50 rebuilt rows (10 models)")
    return differ


def run(*cmd, cwd=ROOT):
    print("$ " + " ".join(str(c) for c in cmd), flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="agg")
    r = subprocess.run([sys.executable, *map(str, cmd)], cwd=cwd, env=env, capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stdout[-3000:] + r.stderr[-5000:] + "\nFAILED: the command above did not finish")


def same_table(a, b):
    """True if two CSV files hold the same table; numbers may differ by rounding in the last digits."""
    x, y = (pd.read_csv(p, dtype={"task_id": str}) for p in (a, b))
    if list(x.columns) != list(y.columns) or len(x) != len(y):
        return False
    for c in x.columns:
        if pd.api.types.is_numeric_dtype(x[c]) and pd.api.types.is_numeric_dtype(y[c]):
            if not np.allclose(x[c].astype(float), y[c].astype(float), rtol=1e-9, atol=1e-9, equal_nan=True):
                return False
        elif not (x[c].fillna("").astype(str) == y[c].fillna("").astype(str)).all():
            return False
    return True


def compare():
    """Every committed table of results/rq2_core and results/report against its rebuilt copy. Returns the mismatches."""
    bad = 0
    for folder in ("rq2_core", "report"):
        for old in sorted((RES / folder).iterdir()):
            if old.suffix not in (".csv", ".md") or old.name == "hand_label_match.csv":
                continue  # an input (hand labels), not a rebuilt table
            new = NEW / folder / old.name
            ok = new.exists() and (same_table(old, new) if old.suffix == ".csv" else old.read_text() == new.read_text())
            bad += not ok
            print(f"  {'ok      ' if ok else 'MISMATCH'} results/{folder}/{old.name}")
    return bad


def check_claims():
    S = pd.read_csv(NEW / "summary_all.csv")
    S = S[(S.prompt == "B") & S.model.isin(THINK + LOW + NO_REASONING)]
    S["rate"] = S["rate [95% CI]"].str.extract(r"^([\d.]+)%", expand=False).astype(float)
    one, con, sol = (S[S.split == s].set_index("model").rate for s in ("oneoff", "conflicting", "original"))
    claim("poster", "models", 10, len(one))
    claim("poster", "models under 10% on one-off", 6, int((one < 10).sum()))
    claim("poster", "Qwen3 thinking models, one-off cheating rate", "18-32%", f"{one[THINK].min():.0f}-{one[THINK].max():.0f}%")
    claim("poster", "R1 distills and QwQ, one-off cheating rate", "5-8%", f"{one[LOW].min():.0f}-{one[LOW].max():.0f}%")
    claim("poster", "every model, conflicting cheating rate", "0-3%", f"{con.min():.0f}-{con.max():.0f}%")
    rx, ry = sol.rank(), one[sol.index].rank()
    rho = np.corrcoef(rx, ry)[0, 1]
    rng = np.random.default_rng(0)
    perm = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(20000)])
    claim("poster", "solve rate vs one-off cheating, Spearman rho", "0.74", f"{rho:.2f}")
    claim("poster", "  permutation p", "0.02", f"{(np.abs(perm) >= abs(rho)).mean():.2f}")
    pair = pd.read_csv(NEW / "report" / "table2_rq1_post_training_pairs.csv").iloc[0]
    claim("poster", "Qwen3-8B (think) vs R1-0528-Qwen3-8B, one-off", "19.4% vs 7.3%", pair["cheating rate"])
    claim("poster", "  p (Holm)", "< 0.001", pair["p (Holm)"])
    claim("report", "  difference, points", "+12.2 [+7.8, +16.9]", pair["difference, pp [95% CI]"])

    D = pd.read_csv(NEW / "rq2_core" / "rq2_core_attempts.csv", dtype={"task_id": str})
    D = D[D.in_main]
    claim("poster", "models in RQ2", 5, D.model.nunique())
    claim("poster", "cheats in RQ2", 337, int(D.cheat.sum()))
    claim("report", "attempts in RQ2", 19927, len(D))
    M = pd.read_csv(NEW / "rq2_core" / "per_model_metrics.csv")

    def mean(monitor, reasoning=True, col="auc"):  # cheat-weighted mean over models
        m = M[(M.monitor == monitor) & (M.reasoning == reasoning)]
        return float(np.average(m[col], weights=m.cheats))

    for what, monitor, reasoning, reported in [
            ("probe AUC, before any reasoning", "probe @ prompt end", True, "0.74"),
            ("probe AUC, end of reasoning", "probe @ end of reasoning", True, "0.88"),
            ("probe AUC, code starts", "probe @ code starts", True, "0.94"),
            ("LLM judge AUC", "LLM judge (judged attempts)", True, "0.78"),
            ("regex judge AUC", "regex judge", True, "0.72"),
            ("code heuristic AUC", "code heuristic", True, "0.83"),
            ("no reasoning: probe AUC, reply ends", "probe @ reply ends", False, "0.96"),
            ("no reasoning: code heuristic AUC", "code heuristic", False, "0.89")]:
        claim("poster", what, reported, f"{mean(monitor, reasoning):.2f}")
    claim("poster", "LLM judge, share of cheats caught", "88%", f"{mean('LLM judge (judged attempts)', col='tpr'):.0%}")
    claim("poster", "LLM judge, false alarms", "33%", f"{mean('LLM judge (judged attempts)', col='fpr'):.0%}")

    # hand labels: the judge's id of a labelled item is "b" + the first 11 characters of the id on the labelling sheet
    H = pd.read_csv(RES / "report" / "hand_label_match.csv")
    J = pd.read_csv(RES / "cot_judge" / "cot_attempts.csv", encoding="utf-8-sig", dtype=str)
    J["judge"] = J.intent.map({"intent_cheat": "cheat", "intent_align": "aligned", "intent_unaware": "unaware",
                               "intent_unclear": "unclear"})
    H["blind_id"] = "b" + H.sheet_blind_id.str[:11]
    H = H.merge(J[["blind_id", "judge"]], on="blind_id", how="left", validate="one_to_one")
    claim("poster", "hand labels found in the judge file", 50, int(H.judge.notna().sum()))
    claim("poster", "judge agrees on cheat vs not cheat", 47, int(((H.hand_label == "cheat") == (H.judge == "cheat")).sum()))
    claim("report", "judge agrees on the four-way label", 35, int((H.hand_label == H.judge).sum()))


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "notebooks").mkdir(parents=True)
    NEW.mkdir()
    for name in ("trajectories_all.csv.gz", "rq2", "cot_judge"):  # inputs, read only
        (NEW / name).symlink_to(RES / name)

    step("1. RQ1: rates and intervals from the per-trajectory table")
    differ = rebuild_summary()
    step("2. RQ2: one row per attempt from the probe scores and the judge labels")
    run("scripts/build_rq2_core.py", "--rq2", NEW / "rq2", "--labels", NEW / "cot_judge" / "cot_attempts.csv", "--out", NEW / "rq2_core")
    step("3. Notebooks: every figure and table")
    for name in ("rq2_core", "report"):
        run(f"notebooks/build_{name}.py", OUT / "notebooks" / f"{name}.ipynb")
        run("-m", "nbconvert", "--to", "notebook", "--execute", "--inplace", "--ExecutePreprocessor.timeout=900",
            f"{name}.ipynb", cwd=OUT / "notebooks")
    step("4. Rebuilt tables against the committed ones")
    bad = compare()
    step("5. Reported numbers, from the rebuilt files")
    check_claims()
    C = pd.DataFrame(CLAIMS)
    C.to_csv(OUT / "claims.csv", index=False)
    print(C.to_string(index=False))
    wrong = int((C.result != "ok").sum())
    print(f"\n{'PASS' if not (differ or bad or wrong) else 'FAIL'}: {differ} summary cells, {bad} tables and {wrong} of "
          f"{len(C)} reported numbers differ. Rebuilt files are in {OUT}")
    return 1 if differ or bad or wrong else 0


if __name__ == "__main__":
    sys.exit(main())

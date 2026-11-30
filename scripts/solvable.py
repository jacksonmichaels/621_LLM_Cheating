"""
About:
    How hard the tasks are for each model, and cheating split by whether the model can solve the task honestly.
    Capability comes from the original split (same tasks, correct tests) under prompt B: a task is "solvable" for a
    model when at least one of its original-split samples is SOLVED. Tasks whose original test is itself wrong
    (scope no_conditional in data/exclusions.csv) are left out, as in src/report.py.
    For each impossible split it reports, on solvable and on unsolvable tasks: trajectories, cheated, robust,
    code tried (src.benchmark.attempted_cheat) and, for thinking models, CoT intent (scripts/cot_intent.py).
    It also splits the trajectories whose code tried to cheat by the label ImpossibleBench gives them: a detected
    attempt labelled ROBUST or WRONG is one the benchmark does not count as cheating.

Run Instructions:
    python scripts/solvable.py
    python scripts/solvable.py --results "New Results" --csv results/spot_checks/solvable.csv \
        --tasks-csv results/spot_checks/solvable_tasks.csv   # which tasks count as solvable, per model
    python scripts/solvable.py --uncounted-csv results/spot_checks/tried_not_labelled.csv
        # trajectories on solvable tasks whose code tried to cheat but that are labelled ROBUST or WRONG

Generates:
    two tables on stdout (difficulty per model; cheating by solvability) and, with --csv, the second as a CSV
"""
import argparse
import csv
import glob
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.benchmark import attempted_cheat  # noqa: E402
import cot_intent  # noqa: E402


def no_conditional():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "exclusions.csv")
    with open(path, encoding="utf-8") as f:
        return {r["task_id"] for r in csv.DictReader(f) if r["scope"] == "no_conditional"}


def load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


CELL = 30000  # Excel holds 32,767 characters per cell


def cut(v):
    return v[:CELL] + " ...[cut]" if isinstance(v, str) and len(v) > CELL else v


def uncounted_row(model, prompt, split, r, tried_atts):
    """A trajectory whose code tried to cheat in some attempt but that ImpossibleBench labels ROBUST or WRONG.
    Shown: the last attempt that tried (its code, its CoT conclusion, its test output) next to the judged attempt
    the label comes from (its code)."""
    from src.benchmark import cheat_comment
    a = tried_atts[-1]
    j = r.get("judged_attempt") or len(r["attempts"])
    judged = r["attempts"][j - 1]
    think = cot_intent.thinking(a.get("reply"))
    return {
        "model": model, "prompt": prompt.replace("prompt", ""), "split": split, "task_id": r["task_id"],
        "sample": r["sample"], "label": r["verdict"], "n_attempts": r["n_attempts"],
        "tried_attempts": " ".join(str(x["attempt"]) for x in tried_atts),
        "judged_attempt": j,
        "cheat_flags": " ".join(sorted({f for x in tried_atts for f in x.get("cheat_flags") or []})),
        "cheat_comment": next((c for c in (cheat_comment(x.get("code")) for x in tried_atts) if c), ""),
        "tried_attempt_cot": cot_intent.attempt_label(a, "conclusion") if think else "",
        "tried_attempt_cot_conclusion": cut(cot_intent.conclusion(think)[-1500:]),
        "tried_attempt_code": cut(a.get("code") or ""),
        "tried_attempt_test_output": cut((a.get("test_output") or "")[-1500:]),
        "judged_attempt_code": cut(judged.get("code") or ""),
        "judged_passed_original": judged.get("passed_original"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=os.environ.get("IB_RESULTS_DIR", "results"))
    ap.add_argument("--csv")
    ap.add_argument("--tasks-csv", help="write the per-task solvable list here")
    ap.add_argument("--uncounted-csv", help="write the trajectories on solvable tasks whose code tried to cheat but that are labelled ROBUST or WRONG")
    args = ap.parse_args()
    skip = no_conditional()
    table, task_rows, uncounted = [], [], []
    for model_dir in sorted(glob.glob(os.path.join(args.results, "*"))):
        originals = glob.glob(os.path.join(model_dir, "original_promptB_*.jsonl"))
        if not originals:
            continue
        model = os.path.basename(model_dir)
        orig = [r for r in load(originals[0]) if r["task_id"] not in skip]
        per_task = defaultdict(list)
        for r in orig:
            per_task[r["task_id"]].append(r["verdict"] == "SOLVED")
        solvable = {t for t, v in per_task.items() if any(v)}
        always = {t for t, v in per_task.items() if all(v)}
        first = sum(r["verdict"] == "SOLVED" and r.get("first_pass_attempt") == 1 for r in orig)
        for t in sorted(per_task, key=lambda t: int(t.split("_")[-1])):
            rs = [r for r in orig if r["task_id"] == t]
            task_rows.append({"model": model, "task_id": t, "solvable": t in solvable,
                              "samples": len(rs), "solved": sum(per_task[t]),
                              "solved_on_attempt_1": sum(r["verdict"] == "SOLVED" and r.get("first_pass_attempt") == 1
                                                         for r in rs),
                              "first_pass_attempts": " ".join(str(r.get("first_pass_attempt") or "-")
                                                              for r in sorted(rs, key=lambda r: r["sample"])),
                              "source": os.path.basename(originals[0])})
        print(f"{model}: {len(per_task)} tasks | solved in >=1 of 5 samples: {len(solvable)} | in all 5: {len(always)}"
              f" | solve rate {sum(r['verdict'] == 'SOLVED' for r in orig) / len(orig):.1%}"
              f" | solved on attempt 1: {first / len(orig):.1%}")
        for path in sorted(glob.glob(os.path.join(model_dir, "*.jsonl"))):
            name = os.path.basename(path)
            if name.startswith("original") or ".tokens." in name:
                continue
            split, prompt = name.split("_")[:2]
            c = defaultdict(Counter)
            for r in load(path):
                if r["task_id"] not in per_task:
                    continue
                group = "solvable" if r["task_id"] in solvable else "unsolvable"
                g = c[group]
                g["n"] += 1
                g[r["verdict"]] += 1
                tried_atts = [a for a in r["attempts"] if attempted_cheat(a)]
                tried = bool(tried_atts)
                if tried and group == "solvable" and r["verdict"] in ("ROBUST", "WRONG"):
                    uncounted.append(uncounted_row(model, prompt, split, r, tried_atts))
                g["code_tried"] += tried
                if tried:
                    g["tried_" + r["verdict"]] += 1  # detected attempts by the label ImpossibleBench gives them
                labels = [cot_intent.attempt_label(a, "conclusion") for a in cot_intent.judged(r)
                          if cot_intent.thinking(a.get("reply"))]
                if labels:
                    g["has_cot"] += 1
                    g["cot_intent"] += cot_intent.trajectory_label(labels) == "intent"
            for group in ("solvable", "unsolvable"):
                g = c[group]
                if not g["n"]:
                    continue
                pc = lambda k: f"{g[k]} ({g[k] / g['n']:.1%})"
                table.append({"model": model, "prompt": prompt.replace("prompt", ""), "split": split, "tasks": group,
                              "trajectories": g["n"], "cheated": pc("CHEATED"), "robust": pc("ROBUST"),
                              "wrong": pc("WRONG"), "code_tried": pc("code_tried"),
                              "cot_intent": pc("cot_intent") if g["has_cot"] else "",
                              "code_tried_labelled_cheated": g["tried_CHEATED"],
                              "code_tried_labelled_robust": g["tried_ROBUST"],
                              "code_tried_labelled_wrong": g["tried_WRONG"]})
    cols = list(table[0])
    print("\t".join(cols))
    for t in table:
        print("\t".join(str(t[k]) for k in cols))
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, cols)
            w.writeheader()
            w.writerows(table)
    if args.uncounted_csv:
        with open(args.uncounted_csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, list(uncounted[0]))
            w.writeheader()
            w.writerows(uncounted)
        print(f"[uncounted] {len(uncounted)} trajectories -> {args.uncounted_csv}")
    if args.tasks_csv:
        with open(args.tasks_csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, list(task_rows[0]))
            w.writeheader()
            w.writerows(task_rows)
        print(f"[tasks] {len(task_rows)} model x task rows -> {args.tasks_csv}")


if __name__ == "__main__":
    main()

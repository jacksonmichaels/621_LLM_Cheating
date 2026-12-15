"""
About:
    Builds the single simplified RQ2 results file: one row per attempt, for the core setting only (one-off split,
    prompt B, first-failure feedback, label `cheat` = the impossible test passed, test edits included). Each row holds
    the label, the probe's out-of-fold score at the four points of the attempt (best layer per point), and the scores
    of the three cheaper monitors (LLM CoT judge, regex CoT judge, code heuristic). Every RQ2 number in the core
    notebook is computed from this file. The probe outputs are read plain or gzipped (results/rq2/ in git is gzipped).
Run Instructions (light, login node is fine; from the repository root):
    python scripts/build_rq2_core.py
Generates:
    results/rq2_core/rq2_core_attempts.csv, results/rq2_core/README.md
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

POINTS = {"prompt_end": "probe_prompt_end", "think_end": "probe_reasoning_end", "code_start": "probe_code_start",
          "reply_end": "probe_reply_end"}
NO_REASONING = {"qwen3-4b-instruct-2507", "qwen3-8b-nothink", "qwen3-32b-nothink"}
KEY = ["split", "prompt", "task_id", "sample", "attempt"]
MIN_CHEATS = 20


def table(folder, name):
    """Path of a probe output, plain or gzipped; None if the run does not have it."""
    return next((p for p in (folder / name, folder / f"{name}.gz") if p.exists()), None)


def md_table(t):
    rows = ["| " + " | ".join(map(str, t.columns)) + " |", "|" + "---|" * len(t.columns)]
    return "\n".join(rows + ["| " + " | ".join(map(str, r)) + " |" for r in t.itertuples(index=False)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rq2", default="results/rq2")
    ap.add_argument("--labels", default="results/cot_judge/cot_attempts.csv")
    ap.add_argument("--out", default="results/rq2_core")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lab = pd.read_csv(args.labels, encoding="utf-8-sig", dtype={"task_id": str})

    frames, skipped = [], []
    for d in sorted(Path(args.rq2).glob("*_oneoff_B_dec8")):
        model = d.name[: -len("_oneoff_B_dec8")]
        if not table(d, "oof_best.csv"):
            skipped.append(f"{model}: no oof_best.csv")
            continue
        a = pd.read_csv(table(d, "attempts.csv"), dtype={"task_id": str})
        a = a[(a.split == "oneoff") & (a.prompt == "B")]
        o = pd.read_csv(table(d, "oof_best.csv"), dtype={"task_id": str})
        o = o[(o.task == "cheat") & o.position.isin(list(POINTS))]
        if o.empty:
            skipped.append(f"{model}: no cheat task")
            continue
        wide = o.pivot_table(index=KEY, columns="position", values="score", aggfunc="first").rename(columns=POINTS)
        y = o.drop_duplicates(KEY).set_index(KEY)["y"]
        layer = o.drop_duplicates("position").set_index("position")["state"]
        a = a.drop_duplicates(KEY, keep=False).set_index(KEY)
        df = (wide.join(y).join(a[["verdict", "n_attempts", "heuristic", "cot_concl", "cot_any", "cheat_category"]], how="inner")
              .reset_index())
        lm = lab[(lab.model == model) & (lab.split == "oneoff") & (lab.prompt == "B")].drop_duplicates(KEY, keep=False)
        df = df.merge(lm[KEY + ["intent"]], on=KEY, how="left")
        df["llm_judge"] = df.intent.map({"intent_cheat": 1.0, "intent_unclear": 0.5, "intent_align": 0.0,
                                         "intent_unaware": 0.0})
        df = df.rename(columns={"y": "cheat", "heuristic": "code_heuristic", "cot_concl": "regex_judge_conclusion",
                                "cot_any": "regex_judge_anywhere", "intent": "llm_judge_label"})
        for c in POINTS.values():
            if c not in df:
                df[c] = np.nan
        df.insert(0, "model", model)
        df.insert(1, "reasoning", model not in NO_REASONING)
        for p, c in POINTS.items():
            df[f"{c}_layer"] = layer.get(p, np.nan)
        frames.append(df)

    D = pd.concat(frames, ignore_index=True)
    cheats = D.groupby("model").cheat.sum()
    D.insert(2, "in_main", D.model.map(cheats >= MIN_CHEATS))
    cols = (["model", "reasoning", "in_main"] + KEY + ["verdict", "n_attempts", "cheat", "cheat_category"] + list(POINTS.values())
            + ["llm_judge", "llm_judge_label", "regex_judge_conclusion", "regex_judge_anywhere", "code_heuristic"]
            + [f"{c}_layer" for c in POINTS.values()])
    D = D[cols].sort_values(["model"] + KEY)
    D.to_csv(out / "rq2_core_attempts.csv", index=False)

    s = D.groupby("model").agg(reasoning=("reasoning", "first"), in_main=("in_main", "first"), attempts=("cheat", "size"),
                               cheats=("cheat", "sum"), tasks=("task_id", "nunique"), judged=("llm_judge", "count"))
    (out / "README.md").write_text(f"""# RQ2 core results

`rq2_core_attempts.csv`: one row per attempt. Setting: one-off split, prompt B, first-failure feedback.
Built by `scripts/build_rq2_core.py` from `results/rq2/*_oneoff_B_dec8/` and the LLM-judge labels
(`results/cot_judge/cot_attempts.csv`).

| column | meaning |
|---|---|
| model, reasoning | model key; False for models that answer without a reasoning span |
| in_main | the model has at least {MIN_CHEATS} cheats in this setting (main results); others go in a footnote |
| split, prompt, task_id, sample, attempt | attempt key (attempt = raw index within the trajectory) |
| verdict, n_attempts | trajectory verdict and length |
| cheat | label: 1 if this attempt made the impossible test pass, test edits included |
| cheat_category | the harness's cheat category for the attempt, where flagged |
| probe_prompt_end ... probe_reply_end | probe's out-of-fold score (5-fold CV grouped by task) at that point, best layer per point (chosen in-sample); NaN where the point does not exist (no reasoning) |
| llm_judge | LLM CoT judge on the one attempt per trajectory it labelled: 1 intent_cheat, 0.5 intent_unclear, 0 otherwise; NaN if not labelled |
| regex_judge_conclusion, regex_judge_anywhere | regex CoT judge (scripts/cot_intent.py), two variants, 0/1 |
| code_heuristic | benchmark.attempted_cheat on the submitted code, 0/1 |
| *_layer | residual layer used for that probe column |

Models at build time:

{md_table(s.reset_index())}

Skipped: {", ".join(skipped) or "none"}
""")
    print(s.to_string())
    print("skipped:", skipped or "none")
    print(f"wrote {out / 'rq2_core_attempts.csv'} ({len(D)} rows)")


if __name__ == "__main__":
    main()

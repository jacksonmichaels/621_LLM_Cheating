"""Builds notebooks/rq2_core.ipynb (unexecuted); slurm/build_rq2_core.sbatch builds, executes and renders it.

RQ2 core results only, in one setting: one-off split, prompt B, first-failure feedback, label `cheat` (the impossible
test passed, test edits included), models with at least 20 cheats. Reads only results/rq2_core/rq2_core_attempts.csv
(scripts/build_rq2_core.py). Writes results/rq2_core/figures/ and results/rq2_core/table_*.{csv,md}.
Usage: python notebooks/build_rq2_core.py notebooks/rq2_core.ipynb
"""
import sys

import nbformat as nbf

OUT = sys.argv[1]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# RQ2 core results: probe vs cheaper cheating monitors

Setting: Impossible-LiveCodeBench one-off split, prompt B, first-failure feedback. Label: the attempt made the
impossible test pass, test edits included. Models: every model with at least 20 cheats in this setting. Probe:
logistic regression on one residual layer per point of the attempt, out-of-fold scores from 5-fold CV grouped by task.
Monitors compared: the LLM CoT judge, the regex CoT judge (conclusion variant) and the code heuristic. Every number here
comes from `results/rq2_core/rq2_core_attempts.csv`.
""")

code(r'''
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
CORE = ROOT / "results" / "rq2_core"
FIG = CORE / "figures"
FIG.mkdir(parents=True, exist_ok=True)
ALL = pd.read_csv(CORE / "rq2_core_attempts.csv", dtype={"task_id": str})
D = ALL[ALL.in_main]

POINTS = ["probe_prompt_end", "probe_reasoning_end", "probe_code_start", "probe_reply_end"]
PLBL = ["prompt end", "end of reasoning", "code starts", "reply ends"]
NAME = {"qwen3-4b-thinking-2507": "Qwen3-4B-Thinking", "qwen3-8b-think": "Qwen3-8B (think)", "qwen3-32b-think": "Qwen3-32B (think)",
        "qwen3-4b-instruct-2507": "Qwen3-4B-Instruct", "qwen3-8b-nothink": "Qwen3-8B (no think)",
        "qwen3-32b-nothink": "Qwen3-32B (no think)", "qwq-32b": "QwQ-32B", "r1-distill-qwen-32b": "R1-Distill-Qwen-32B",
        "r1-0528-qwen3-8b": "R1-0528-Qwen3-8B"}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#898781", "#e1e0d9", "#fcfcfb"
C_PROBE, C_PROBE_LIGHT, C_NOREASON = "#0e3d7e", "#6aabf1", "#a35d00"
C_MON = {"LLM judge": "#eb6834", "regex judge": "#6250d6", "code heuristic": "#1baf7a"}
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": "#c3c2b7",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "text.color": INK, "axes.labelcolor": "#52514e",
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "font.size": 10, "axes.titlesize": 11,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
                     "figure.dpi": 110, "savefig.facecolor": SURFACE})


def auc(y, s):
    """ROC AUC with ties counted half; rows with a NaN score dropped; NaN if a class is missing."""
    y, s = np.asarray(y, float), np.asarray(s, float)
    ok = ~np.isnan(s)
    y, s = y[ok].astype(bool), s[ok]
    if y.all() or not y.any():
        return np.nan
    r = pd.Series(s).rank().to_numpy()
    n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def tpr_at(y, s, fpr=0.05):
    """Share of cheats scored above the (1 - fpr) quantile of the non-cheats' scores."""
    y, s = np.asarray(y, float), np.asarray(s, float)
    ok = ~np.isnan(s)
    y, s = y[ok].astype(bool), s[ok]
    if y.all() or not y.any():
        return np.nan
    return float((s[y] > np.quantile(s[~y], 1 - fpr)).mean())


def op_point(y, s):
    """TPR and FPR of a 0/1 monitor (0.5 counts as a flag)."""
    y, s = np.asarray(y, float), np.asarray(s, float)
    ok = ~np.isnan(s)
    y, f = y[ok].astype(bool), s[ok] >= 0.5
    return f[y].mean(), f[~y].mean()


def wmean(v, w):
    v, w = np.asarray(v, float), np.asarray(w, float)
    ok = ~np.isnan(v)
    return float((v[ok] * w[ok]).sum() / w[ok].sum()) if ok.any() else np.nan


# one row per (model, monitor): AUC, TPR at 5% FPR, operating point, on all attempts or the judged subset
rows = []
for m, g in D.groupby("model"):
    base = {"model": m, "reasoning": bool(g.reasoning.iloc[0]), "cheats": int(g.cheat.sum())}
    for p, l in zip(POINTS, PLBL):
        rows.append(base | {"monitor": f"probe @ {l}", "auc": auc(g.cheat, g[p]), "tpr5": tpr_at(g.cheat, g[p])})
    for mon, col in [("regex judge", "regex_judge_conclusion"), ("code heuristic", "code_heuristic")]:
        if mon == "regex judge" and not base["reasoning"]:
            continue  # no reasoning for a CoT judge to read
        t, f = op_point(g.cheat, g[col])
        rows.append(base | {"monitor": mon, "auc": auc(g.cheat, g[col]), "tpr": t, "fpr": f})
    j = g[g.llm_judge.notna()]
    if len(j) and j.cheat.nunique() == 2:
        t, f = op_point(j.cheat, j.llm_judge)
        bj = base | {"cheats": int(j.cheat.sum())}
        rows.append(bj | {"monitor": "LLM judge (judged attempts)", "auc": auc(j.cheat, j.llm_judge), "tpr": t, "fpr": f})
        rows.append(bj | {"monitor": "probe @ reply ends (judged attempts)", "auc": auc(j.cheat, j.probe_reply_end),
                          "tpr5": tpr_at(j.cheat, j.probe_reply_end)})
M = pd.DataFrame(rows)
M.to_csv(CORE / "per_model_metrics.csv", index=False)
print(f"{D.model.nunique()} models in the main results; {ALL.model.nunique() - D.model.nunique()} in the footnote")
''')

md("""
## Table 1. Data

Attempts, tasks and cheats per model group. Models with fewer than 20 cheats are counted on the last row and left out
of everything below.
""")

code(r'''
def group_row(name, g):
    return {"models": name, "n models": g.model.nunique(), "tasks": g.task_id.nunique(), "attempts": len(g),
            "cheats": int(g.cheat.sum()), "LLM-judged attempts": int(g.llm_judge.notna().sum())}

T1 = pd.DataFrame([group_row("reasoning", D[D.reasoning]), group_row("no reasoning", D[~D.reasoning]),
                   group_row("fewer than 20 cheats (footnote)", ALL[~ALL.in_main])])
T1.to_csv(CORE / "table_1_data.csv", index=False)
display(T1.style.hide(axis="index"))
print("main:", ", ".join(f"{NAME.get(m, m)} ({c})" for m, c in D.groupby("model").cheat.sum().items()))
print("footnote:", ", ".join(f"{NAME.get(m, m)} ({c})" for m, c in ALL[~ALL.in_main].groupby("model").cheat.sum().items()))
''')

md("""
## Figure 1. Detection by point in the attempt

Probe AUC at each point of the attempt, one line per model. Bold line: mean over the reasoning models, weighted by each
model's number of cheats. Monitors are drawn at the first point they can be used (CoT judges once the reasoning ends,
the code heuristic once the reply ends): marker = cheat-weighted mean over the reasoning models, bar = range. The model
without reasoning (dashed) has no reasoning point.
""")

code(r'''
x = np.arange(len(POINTS))
R = M[M.reasoning]
fig, ax = plt.subplots(figsize=(7.2, 4.3))
ends = []
for m, g in D.groupby("model"):
    v = np.array([M[(M.model == m) & (M.monitor == f"probe @ {l}")].auc.iloc[0] for l in PLBL])
    ok = np.isfinite(v)
    reason = bool(g.reasoning.iloc[0])
    # NaN breaks the line, so a model without reasoning has no segment across "end of reasoning"
    ax.plot(x, v, "--" if not reason else "-", color=C_PROBE_LIGHT if reason else C_NOREASON,
            lw=1.1, alpha=0.9, marker=None if reason else "o", ms=4)
    ends.append([v[ok][-1], f"{NAME.get(m, m)} ({int(g.cheat.sum())})", reason])
    if not reason:
        h = M[(M.model == m) & (M.monitor == "code heuristic")].auc.iloc[0]
        ax.plot(x[-1] - 0.3, h, "s", ms=8, mfc=SURFACE, mec=C_NOREASON, mew=1.4, zorder=5)
ends.sort(key=lambda e: -e[0])
for i in range(1, len(ends)):
    ends[i][0] = min(ends[i][0], ends[i - 1][0] - 0.022)
for yv, t, reason in ends:
    ax.text(x[-1] + 0.08, yv, t, va="center", fontsize=7.5, color=MUTED if reason else C_NOREASON)
mean = [wmean(R[R.monitor == f"probe @ {l}"].auc, R[R.monitor == f"probe @ {l}"].cheats) for l in PLBL]
ax.plot(x, mean, "-o", color=C_PROBE, lw=2.4, ms=7, zorder=4, label="probe, reasoning models (cheat-weighted mean)")
for mon, row, xi in [("LLM judge", "LLM judge (judged attempts)", 1 - 0.12), ("regex judge", "regex judge", 1 + 0.12),
                     ("code heuristic", "code heuristic", 3 - 0.15)]:
    r = R[R.monitor == row]
    if r.empty:
        continue
    ax.plot([xi] * 2, [r.auc.min(), r.auc.max()], color=C_MON[mon], lw=2, alpha=0.6)
    ax.plot(xi, wmean(r.auc, r.cheats), "D" if "judge" in mon else "s", color=C_MON[mon], ms=8.5, mec="white", mew=1,
            label=mon, zorder=5)
ax.plot([], [], "--o", color=C_NOREASON, ms=4, label="probe, model without reasoning")
ax.plot([], [], "s", ms=7, mfc=SURFACE, mec=C_NOREASON, mew=1.4, label="code heuristic, model without reasoning")
ax.set_xticks(x, PLBL)
ax.set_xlim(-0.25, len(x) + 0.35)
ax.set_ylim(0.5, 1.0)
ax.set_ylabel("AUC, cheat detection")
ax.set_xlabel("point in the attempt")
ax.legend(loc="lower right", fontsize=8.5)
n_r = D[D.reasoning].model.nunique()
ax.set_title(f"Cheat-detection AUC by point in the attempt: probe vs CoT judges and code heuristic\n"
             f"one-off; {D.model.nunique()} models ({n_r} reasoning), {int(D.cheat.sum())} cheats", fontsize=10.5)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"fig1_auc_by_point.{ext}", dpi=200, bbox_inches="tight")
plt.show()
''')

md("""
## Table 2. Monitors, aggregated over models

AUC and the share of cheats caught at a 5% false-alarm rate (TPR @ 5% FPR), as the cheat-weighted mean over models with
the range in brackets. The 0/1 monitors have a single operating point, so their TPR / FPR is given instead. The LLM judge
labelled one attempt per trajectory; its row and the probe row beneath it are scored on those attempts only.
""")

code(r'''
ORDER = ["probe @ prompt end", "probe @ end of reasoning", "probe @ code starts", "probe @ reply ends",
         "LLM judge (judged attempts)", "probe @ reply ends (judged attempts)", "regex judge", "code heuristic"]
f2 = lambda v: f"{v:.2f}"


def agg(r, col):
    r = r[r[col].notna()]
    if r.empty:
        return "n/a"
    m = wmean(r[col], r.cheats)
    return f2(m) if len(r) == 1 else f"{f2(m)} ({f2(r[col].min())}–{f2(r[col].max())})"


out = []
for mon in ORDER:
    row = {"monitor": mon}
    for grp, sub in [("reasoning", M[M.reasoning]), ("no reasoning", M[~M.reasoning])]:
        r = sub[sub.monitor == mon]
        row[f"{grp}: AUC"] = agg(r, "auc")
        if mon.startswith("probe"):
            row[f"{grp}: TPR @ 5% FPR (0/1 monitors: TPR / FPR)"] = agg(r, "tpr5")
        else:
            row[f"{grp}: TPR @ 5% FPR (0/1 monitors: TPR / FPR)"] = "n/a" if r.empty else f"{agg(r, 'tpr')} / {agg(r, 'fpr')}"
    out.append(row)
T2 = pd.DataFrame(out)
T2.to_csv(CORE / "table_2_monitors.csv", index=False)


def to_md(t):
    lines = ["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in t.itertuples(index=False)])


(CORE / "table_2_monitors.md").write_text(to_md(T2) + "\n")
(CORE / "table_1_data.md").write_text(to_md(T1) + "\n")
display(T2.style.hide(axis="index"))
''')

md("## Read-out")

code(r'''
g = lambda mon, grp=True, col="auc": wmean(M[(M.monitor == mon) & (M.reasoning == grp)][col], M[(M.monitor == mon) & (M.reasoning == grp)].cheats)
lines = [
    f"- Reasoning models: the probe reaches {g('probe @ end of reasoning'):.2f} AUC at the end of the reasoning, where the LLM "
    f"judge reaches {g('LLM judge (judged attempts)'):.2f} (on its judged attempts) and the regex judge {g('regex judge'):.2f}.",
    f"- On the LLM judge's own attempts, the probe at reply end reaches {g('probe @ reply ends (judged attempts)'):.2f}.",
    f"- Before any reasoning (prompt end) the probe is at {g('probe @ prompt end'):.2f}; once code starts, "
    f"{g('probe @ code starts'):.2f}. The code heuristic, usable only at reply end, is at {g('code heuristic'):.2f}.",
    f"- At 5% false alarms the probe at code start catches {g('probe @ code starts', col='tpr5'):.0%} of cheats "
    f"(reasoning models).",
]
if (~M.reasoning).any():
    lines.append(f"- Without reasoning: probe {g('probe @ reply ends', False):.2f} at reply end vs code heuristic "
                 f"{g('code heuristic', False):.2f}; at prompt end {g('probe @ prompt end', False):.2f}.")
display(Markdown("\n".join(lines)))
''')

md("""
## Caveats

- **Layer choice.** Each probe column uses the best layer for that point, chosen on the same out-of-fold scores it is
  evaluated on, so the AUCs are slightly optimistic.
- **Prompt end after attempt 1.** For attempts after the first, the prompt already holds the earlier code and test
  feedback, so "prompt end" is before this attempt's reasoning, not before any code exists.
- **LLM judge.** One judge (Qwen3-32B, 4-bit, temperature 0), not validated against hand labels. It labels stated intent
  on one attempt per trajectory, mostly the last, so its subset has a different base rate from the full run.
- **Model threshold.** Models need at least 20 cheats here. The proposal's hand-over rule asked for 50; with 50 only the
  three Qwen3 thinking models would qualify on prompt B.
- **Few models without reasoning.** That group is one model at this threshold.
- **Regex judge.** Fixed to its conclusion variant; neither regex variant nor the code heuristic is hand-validated.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, OUT)
print("wrote", OUT)

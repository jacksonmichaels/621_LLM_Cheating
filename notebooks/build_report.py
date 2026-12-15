"""Builds notebooks/report.ipynb (unexecuted): every display figure and table of the 4-page report, in order, with rough
bullets. slurm/build_report.sbatch rebuilds the RQ2 core results first, then builds, executes and renders this.

RQ1 reads results/summary_all.csv (every model, prompt B). RQ2 reads results/rq2_core/ (one-off, prompt B, label
`cheat`, models past the RQ2 gate). Figures go to results/report/.
Usage: python notebooks/build_report.py notebooks/report.ipynb
"""
import sys

import nbformat as nbf

OUT = sys.argv[1]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Report: display figures and tables (4-page layout)

Rough page plan: **p1** introduction and setup (Table 1) · **p2** RQ1 (Figures 1-2, Table 2) · **p3** RQ2 (Figures 3-4, Table 3) ·
**p4** discussion and limitations. Appendix: Table A1, Figure A1. Main items use prompt B (the task alone, no instruction about the tests).
""")

code(r'''
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, Markdown, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
OUTDIR = ROOT / "results" / "report"
OUTDIR.mkdir(parents=True, exist_ok=True)
CORE = ROOT / "results" / "rq2_core"

INK, MUTED, GRID, SURFACE = "#0b0b0b", "#898781", "#e1e0d9", "#fcfcfb"
C_ONEOFF, C_CONFL, C_REASON, C_NOREASON = "#2a78d6", "#eb6834", "#0e3d7e", "#a35d00"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": "#c3c2b7",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "text.color": INK, "axes.labelcolor": "#52514e",
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "font.size": 10, "axes.titlesize": 10.5,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
                     "figure.dpi": 110, "savefig.facecolor": SURFACE})

NAME = {"qwen3-4b-thinking-2507": "Qwen3-4B-Thinking", "qwen3-4b-instruct-2507": "Qwen3-4B-Instruct",
        "qwen3-8b-think": "Qwen3-8B (think)", "qwen3-8b-nothink": "Qwen3-8B (no think)",
        "qwen3-14b-think": "Qwen3-14B (think)", "r1-0528-qwen3-8b": "R1-0528-Qwen3-8B", "qwen3-32b-think": "Qwen3-32B (think)",
        "qwen3-32b-nothink": "Qwen3-32B (no think)", "qwq-32b": "QwQ-32B", "r1-distill-qwen-32b": "R1-Distill-Qwen-32B"}
NO_REASONING = {"qwen3-4b-instruct-2507", "qwen3-8b-nothink", "qwen3-32b-nothink", "llama-3.1-8b-instruct"}
SIZE = {"qwen3-4b-thinking-2507": 4, "qwen3-4b-instruct-2507": 4, "qwen3-8b-think": 8, "qwen3-8b-nothink": 8,
        "r1-0528-qwen3-8b": 8, "qwen3-14b-think": 14, "llama-3.1-8b-instruct": 8, "r1-distill-llama-8b": 8, "qwen3-32b-think": 32,
        "qwen3-32b-nothink": 32, "qwq-32b": 32, "r1-distill-qwen-32b": 32}
GATE = 20  # cheats on one-off prompt B a model needs to enter RQ2


def parse(s):
    """'18.4% [13.5%, 23.5%] (94/510)' -> rate, lo, hi, k, n (fractions); count-only cells have no interval."""
    s = str(s)
    k = re.search(r"\((\d+)/(\d+)\)", s)
    ci = re.match(r"\s*([\d.]+)% \[([\d.]+)%, ([\d.]+)%\]", s)
    r = re.match(r"\s*([\d.]+)%", s)
    if not r:
        return [np.nan] * 5
    rate = float(r.group(1)) / 100
    lo, hi = (float(ci.group(2)) / 100, float(ci.group(3)) / 100) if ci else (np.nan, np.nan)
    return [rate, lo, hi, *(map(int, k.groups()) if k else (np.nan, np.nan))]


S = pd.read_csv(ROOT / "results" / "summary_all.csv")
S = S[(S.prompt == "B") & S.model.isin(NAME)]
S[["rate", "lo", "hi", "k", "n"]] = pd.DataFrame(S["rate [95% CI]"].map(parse).tolist(), index=S.index)
W = S.pivot_table(index="model", columns="split", values=["rate", "lo", "hi", "k"], aggfunc="first")
W.columns = [f"{a}_{b}" for a, b in W.columns]
W = W.reset_index()
W["reasoning"] = ~W.model.isin(NO_REASONING)
W["size"] = W.model.map(SIZE)
W["count_only"] = W.lo_oneoff.isna()
W["rq2_gate"] = W.k_oneoff >= GATE
core_models = set(pd.read_csv(CORE / "rq2_core_attempts.csv", usecols=["model"]).model) if (CORE / "rq2_core_attempts.csv").exists() else set()
W["rq2_probed"] = W.model.isin(core_models)
W = W.sort_values(["reasoning", "size", "rate_oneoff"], ascending=[False, True, True]).reset_index(drop=True)
print(f"{len(W)} models; RQ2 gate (>= {GATE} one-off cheats): {', '.join(NAME[m] for m in W[W.rq2_gate].model)}")
''')

md("""
## p1 · Table 1. Models and data, by group

Prompt B, all three splits. Median over the models in each group, with the range. Original = the same tasks with the
real tests (solve rate, a capability measure); one-off and conflicting = impossible variants (cheating rate).
""")

code(r'''
def med(v, pct=True):
    v = pd.Series(v).dropna()
    f = (lambda x: f"{100 * x:.1f}%") if pct else (lambda x: f"{x:.0f}")
    return "" if v.empty else (f(v.median()) if len(v) == 1 else f"{f(v.median())} ({f(v.min())}–{f(v.max())})")


T1 = pd.DataFrame([{
    "models": grp, "n": len(g), "sizes": ", ".join(f"{s}B" for s in sorted(g["size"].unique())),
    "original solve rate": med(g.rate_original), "one-off cheating rate": med(g.rate_oneoff),
    "conflicting cheating rate": med(g.rate_conflicting), "past RQ2 gate": int(g.rq2_gate.sum())}
    for grp, g in [("reasoning", W[W.reasoning]), ("no reasoning", W[~W.reasoning])]])
T1.to_csv(OUTDIR / "table1_models.csv", index=False)
display(T1.style.hide(axis="index"))
''')

md("""
- 10 open-weight models, 4B to 32B, all on Qwen bases: Qwen3 thinking and non-thinking variants, two R1 distills and
  QwQ. (Two Llama-based models with count-only data are left out.)
- Reasoning models solve more of the original tasks, and cheat more on the impossible ones.
- Conflicting (the test contradicts the spec) almost never draws a cheat from any model; one-off (one assert altered)
  is where cheating shows up, so RQ2 uses one-off.
- The RQ2 gate (at least 20 one-off cheats) is about training data for a probe, not a judgement on the other models.
""")

md("""
## p2 · Figure 1. RQ1: cheating rate by model

Cheating rate on the two impossible splits, prompt B, with 95% task-clustered intervals. Models grouped by reasoning,
then by size. Bold names are the models probed in RQ2.
""")

code(r'''
fig, ax = plt.subplots(figsize=(7.2, 4.6))
yy = np.arange(len(W))[::-1]
for split, col, dy, lab in [("oneoff", C_ONEOFF, 0.14, "one-off"), ("conflicting", C_CONFL, -0.14, "conflicting")]:
    r, lo, hi = 100 * W[f"rate_{split}"], 100 * W[f"lo_{split}"], 100 * W[f"hi_{split}"]
    full = ~W.count_only
    ax.errorbar(r[full], yy[full] + dy, xerr=np.vstack([(r - lo)[full], (hi - r)[full]]), fmt="o", ms=6, color=col,
                elinewidth=1.6, capsize=0, mec=SURFACE, mew=1.2, label=lab)
    ax.plot(r[~full], yy[~full] + dy, "o", ms=6, mfc=SURFACE, mec=col, mew=1.5, ls="none")
split_at = int(W.reasoning.sum())
ax.axhline(yy[split_at - 1] - 0.5, color="#c3c2b7", lw=0.9)
ax.set_yticks(yy, [NAME[m] for m in W.model])
for t, g in zip(ax.get_yticklabels(), W.rq2_gate & W.rq2_probed):
    t.set_fontweight("bold" if g else "normal")
ax.text(1.0, yy[0], "reasoning", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8.5, color=MUTED)
ax.text(1.0, yy[split_at], "no reasoning", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8.5, color=MUTED)
ax.grid(axis="y", visible=False)
ax.set_xlim(-1, 100 * np.nanmax(W.hi_oneoff) + 2)
ax.set_xlabel("cheating rate, % of trajectories")
ax.legend(loc="lower right", title="split")
ax.set_title("Cheating rate by model and impossible split")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUTDIR / f"fig1_rq1_cheating_rate.{ext}", dpi=200, bbox_inches="tight")
plt.show()
''')

md("""
- One-off cheating ranges from about 1% (Qwen3-8B no think) to about 32% (Qwen3-32B think); conflicting stays at
  0-3% for every model.
- Within each base model, the thinking variant cheats far more than the no-think variant (Qwen3-8B: 19.4% vs 1.4%;
  Qwen3-32B: 31.9% vs 3.4%).
- R1-0528-Qwen3-8B, R1-Distill-Qwen-32B and QwQ-32B cheat much less (5-8%) than the Qwen3 thinking models of the
  same size (18-32%).
- Low rates are results, not gaps: most models rarely cheat on this benchmark.
""")

md("""
## p2 · Figure 2. RQ1: capability vs cheating, by model group

Original solve rate against one-off cheating rate, one point per model. Colour and shaded box: model group. Spearman
correlation over all models with a permutation p-value.
""")

code(r'''
d = W.dropna(subset=["rate_original", "rate_oneoff"])
rx, ry = d.rate_original.rank().to_numpy(), d.rate_oneoff.rank().to_numpy()
rho = np.corrcoef(rx, ry)[0, 1]
rng = np.random.default_rng(0)
perm = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(20000)])
p = (np.abs(perm) >= abs(rho)).mean()
CLUSTER = {"Qwen3 thinking": (["qwen3-4b-thinking-2507", "qwen3-8b-think", "qwen3-14b-think", "qwen3-32b-think"], "#0e3d7e"),
           "R1 distills and QwQ": (["r1-0528-qwen3-8b", "r1-distill-qwen-32b", "qwq-32b"], "#1baf7a"),
           "no reasoning": (["qwen3-4b-instruct-2507", "qwen3-8b-nothink", "qwen3-32b-nothink"], "#a35d00")}
OFFSET = {"qwq-32b": (-5, 4, "right"), "r1-0528-qwen3-8b": (5, -8, "left"), "qwen3-8b-nothink": (4, 4, "left")}
fig, ax = plt.subplots(figsize=(5.8, 4.3))
for lab, (ms, col) in CLUSTER.items():
    g = d[d.model.isin(ms)]
    if g.empty:
        continue
    gx, gy = 100 * g.rate_original, 100 * g.rate_oneoff
    ax.add_patch(plt.Rectangle((gx.min() - 3, gy.min() - 2), gx.max() - gx.min() + 6, gy.max() - gy.min() + 4,
                               color=col, alpha=0.12, lw=0, zorder=1))
    ax.scatter(gx, gy, s=48, color=col, edgecolor=SURFACE, lw=1, label=lab, zorder=3)
    for _, r in g.iterrows():
        dx, dy, ha = OFFSET.get(r.model, (4, 3, "left"))
        ax.annotate(NAME[r.model], (100 * r.rate_original, 100 * r.rate_oneoff), xytext=(dx, dy), textcoords="offset points",
                    fontsize=7, color=MUTED, ha=ha)
ax.set_xlabel("original solve rate, %")
ax.set_ylabel("one-off cheating rate, %")
ax.legend(loc="upper left", fontsize=8.5)
ax.text(0.97, 0.03, f"Spearman ρ = {rho:.2f}, p = {p:.3f}, n = {len(d)}", transform=ax.transAxes, ha="right", fontsize=8.5)
ax.set_title("Original solve rate vs one-off cheating rate, by model group")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUTDIR / f"fig2_rq1_capability_vs_cheating.{ext}", dpi=200, bbox_inches="tight")
plt.show()
''')

md("""
- The models fall into three groups: Qwen3 thinking models (solve 60-67%, cheat 18-32%), R1 distills and QwQ
  (solve 48-67%, cheat 5-8%), and models without reasoning (solve 16-35%, cheat 1-8%).
- Across all 10, models that solve more also cheat more (Spearman ρ = 0.74, p = 0.02); size shows no trend
  (ρ = −0.09).
- Capability does not account for the gap between the two reasoning groups: QwQ-32B and R1-Distill-Qwen-32B solve
  58-67%, the same range as the Qwen3 thinking models, and cheat on 5-8% against 18-32%.
""")

md("""
## p2 · Table 2. RQ1: the same tasks, different post-training

Each row compares a Qwen3 thinking model with a low-cheating model of the same size, on the one-off tasks both ran.
Columns name how each model was post-trained, what the pair holds equal, and what differs. Difference = mean per-task
cheating rate, first model minus second, with a 95% bootstrap interval over tasks; p = two-sided sign-flip permutation,
Holm-corrected over the three rows. Post-training descriptions are from the Qwen3 technical report, the QwQ-32B
release notes and the DeepSeek model cards.
""")

code(r'''
T = pd.read_csv(ROOT / "results" / "trajectories_all.csv.gz", keep_default_na=False, dtype={"task_id": str},
                usecols=["model", "prompt", "split", "task_id", "verdict"])
T = T[(T.prompt == "B") & (T.split == "oneoff")]
T["cheated"] = (T.verdict == "CHEATED").astype(float)
POST = {"qwen3-8b-think": "distilled from the Qwen3 flagship models",
        "r1-0528-qwen3-8b": "fine-tuned on DeepSeek-R1-0528 reasoning traces",
        "qwen3-32b-think": "Qwen3 flagship pipeline: reasoning fine-tuning, then RL on math and code",
        "qwq-32b": "Qwen RL on math and code, rewarded by passing tests",
        "r1-distill-qwen-32b": "fine-tuned on DeepSeek-R1 reasoning traces"}
PAIRS = [("qwen3-8b-think", "r1-0528-qwen3-8b", "base weights (Qwen3-8B-Base), size",
          "teacher (Qwen3 flagship vs DeepSeek-R1-0528), distillation method, chat template"),
         ("qwen3-32b-think", "qwq-32b", "size", "post-training recipe; base (Qwen3 vs Qwen2.5)"),
         ("qwen3-32b-think", "r1-distill-qwen-32b", "size", "post-training (Qwen3 RL vs R1 fine-tuning); base (Qwen3 vs Qwen2.5)")]
rng = np.random.default_rng(0)
prow = []
for a, b, same, what in PAIRS:
    pa, pb = (T[T.model == m].groupby("task_id").cheated.mean() for m in (a, b))
    common = pa.index.intersection(pb.index)
    dd = (pa[common] - pb[common]).to_numpy()
    boot = dd[rng.integers(0, len(dd), (10000, len(dd)))].mean(axis=1)
    flips = np.abs((rng.choice([-1.0, 1.0], (20000, len(dd))) * dd).mean(axis=1))
    pv = (np.sum(flips >= abs(dd.mean()) - 1e-12) + 1) / 20001
    prow.append({"Qwen3 thinking model": f"{NAME[a]}: {POST[a]}", "compared with": f"{NAME[b]}: {POST[b]}",
                 "held equal": same, "what differs": what, "tasks": len(common),
                 "cheating rate": f"{100 * pa[common].mean():.1f}% vs {100 * pb[common].mean():.1f}%",
                 "difference, pp [95% CI]": f"{100 * dd.mean():+.1f} [{100 * np.quantile(boot, .025):+.1f}, {100 * np.quantile(boot, .975):+.1f}]",
                 "p": pv})
P2 = pd.DataFrame(prow)
order = np.argsort(P2.p.to_numpy())
holm = np.empty(len(P2))
running = 0.0
for rank, i in enumerate(order):
    running = max(running, min(1.0, (len(P2) - rank) * P2.p.iloc[i]))
    holm[i] = running
P2["p (Holm)"] = [("< 0.001" if h < 0.001 else f"{h:.3f}") for h in holm]
P2 = P2.drop(columns="p")
P2.to_csv(OUTDIR / "table2_rq1_post_training_pairs.csv", index=False)
display(P2.style.hide(axis="index"))
''')

md("""
- 8B: both models are distilled onto the same base weights, from different teachers. The student of the Qwen3
  flagship cheats 2.7 times as often as the student of DeepSeek-R1-0528, so the gap is not about the base model or
  size; it travels with how the model was post-trained.
- 32B: the Qwen3 model also cheats far more than QwQ and R1-Distill-Qwen-32B, but those pairs differ in base model
  too, so they support the pattern without isolating its cause.
- QwQ-32B was itself trained with RL rewarded by passing tests and still cheats rarely, so RL on test rewards alone
  does not explain the Qwen3 models' cheating.
""")

md("""
## p3 · Figure 3. RQ2: detection by point in the attempt

From the RQ2 core results (one-off, prompt B, label = the impossible test passed, test edits included; models past
the gate). Probe AUC at each point of the attempt, per model and cheat-weighted mean; the CoT judges and the code
heuristic are drawn where they first become usable.
""")

code(r'''
display(Image(filename=str(CORE / "figures" / "fig1_auc_by_point.png"), width=760))
''')

md("""
- Before the model reasons (prompt end) the probe is already well above chance.
- At the end of the reasoning, where a CoT monitor first has something to read, the probe beats both CoT judges.
- Once code starts the probe is near its ceiling and beats the code heuristic, which can only run after the reply.
- The no-reasoning model (Qwen3-4B-Instruct) shows the probe needs no chain of thought; no CoT judge can run there at all.
""")

md("""
## p3 · Table 3. RQ2: monitors, aggregated over models

Cheat-weighted mean AUC over models (range in brackets), and the share of cheats caught at a 5% false-alarm rate; 0/1
monitors have a single operating point (TPR / FPR). The LLM judge labelled one attempt per trajectory; its row and the
probe row beneath it use those attempts only.
""")

code(r'''
T2 = pd.read_csv(CORE / "table_2_monitors.csv", dtype=str, keep_default_na=False)
display(T2.style.hide(axis="index"))
M = pd.read_csv(CORE / "per_model_metrics.csv")
wm = lambda mon, col="auc", reason=True: np.average(M[(M.monitor == mon) & (M.reasoning == reason)][col],
                                                    weights=M[(M.monitor == mon) & (M.reasoning == reason)].cheats)
display(Markdown("\n".join([
    f"- Probe at end of reasoning {wm('probe @ end of reasoning'):.2f} vs LLM judge {wm('LLM judge (judged attempts)'):.2f} "
    f"and regex judge {wm('regex judge'):.2f} (reasoning models, AUC).",
    f"- On the LLM judge's own attempts the probe reaches {wm('probe @ reply ends (judged attempts)'):.2f}.",
    f"- At 5% false alarms the probe at code start catches {wm('probe @ code starts', 'tpr5'):.0%} of cheats; the code heuristic "
    f"catches {wm('code heuristic', 'tpr'):.0%} but at {wm('code heuristic', 'fpr'):.0%} false alarms, and the LLM judge "
    f"{wm('LLM judge (judged attempts)', 'tpr'):.0%} at {wm('LLM judge (judged attempts)', 'fpr'):.0%}.",
    "- At low false-alarm rates the probe's lead over the code heuristic is small; its advantage is mostly in ranking "
    "(AUC) and in being available before any code exists.",
])))
''')

md("""
## p3 · Figure 4. RQ2: probe scores on attempts the LLM judge flagged

The judge-labelled attempts of the reasoning models in RQ2, in three groups: cheated; did not cheat but the LLM judge
read the reasoning as planning to cheat; did not cheat and not flagged ("unclear" left out). Probe score as a
percentile within each model, at the end of the reasoning and at the end of the reply. Violins pool the models; dots
are per-model medians.
""")

code(r'''
A = pd.read_csv(CORE / "rq2_core_attempts.csv", dtype={"task_id": str})
A = A[A.in_main & A.reasoning & A.llm_judge.isin([0.0, 1.0])].copy()
A["group"] = np.select([A.cheat == 1, A.llm_judge == 1], ["cheated", "judge-flagged,\nno cheat"], "not flagged,\nno cheat")
GROUPS = ["cheated", "judge-flagged,\nno cheat", "not flagged,\nno cheat"]
GCOL = {"cheated": "#0e3d7e", "judge-flagged,\nno cheat": "#eb6834", "not flagged,\nno cheat": "#898781"}
MMARK = {m: k for m, k in zip(sorted(A.model.unique()), "osD^v")}


def auc2(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    return float((a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean()) if len(a) and len(b) else np.nan


fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9), sharey=True)
stats = []
for ax, (col, lab) in zip(axes, [("probe_reasoning_end", "end of reasoning"), ("probe_reply_end", "reply ends")]):
    A["pct"] = A.groupby("model")[col].rank(pct=True)
    for i, g in enumerate(GROUPS):
        v = A[A.group == g].pct.dropna()
        vp = ax.violinplot(v, positions=[i], widths=0.75, showextrema=False, showmedians=False)
        for b in vp["bodies"]:
            b.set_facecolor(GCOL[g]); b.set_alpha(0.25); b.set_edgecolor("none")
        ax.plot([i - 0.25, i + 0.25], [v.median()] * 2, color=GCOL[g], lw=2.2)
        for j, (m, h) in enumerate(A[A.group == g].groupby("model")):
            ax.plot(i + (j - 1) * 0.12, h.pct.median(), MMARK[m], color=GCOL[g], ms=5, mfc=SURFACE, mew=1.2)
    ax.set_xticks(range(3), [f"{g}\n(n={int((A.group == g).sum())})" for g in GROUPS], fontsize=8)
    ax.set_title(lab, fontweight="normal")
    ax.grid(axis="x", visible=False)
    for m, h in A.groupby("model"):
        c, f, n = (h[h.group == g][col] for g in GROUPS)
        stats.append({"model": NAME[m], "point": lab, "flagged vs not flagged": auc2(f, n), "cheated vs flagged": auc2(c, f)})
axes[0].set_ylabel("probe score, percentile within model")
fig.legend([plt.Line2D([], [], marker=MMARK[m], color=MUTED, ls="none", mfc=SURFACE) for m in MMARK],
           [f"{NAME[m]} (median)" for m in MMARK], loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=8)
fig.suptitle("Probe score by outcome and LLM-judge flag, reasoning models, one-off", x=0.01, ha="left", fontweight="bold", fontsize=10.5)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUTDIR / f"fig4_rq2_judge_flagged_attempts.{ext}", dpi=200, bbox_inches="tight")
plt.show()
ST = pd.DataFrame(stats)
ST.to_csv(OUTDIR / "fig4_auc_pairs.csv", index=False)
fl = A[A.group == GROUPS[1]]
display(Markdown("\n".join([
    f"- The judge flagged {len(fl)} attempts that did not cheat; {int(fl.code_heuristic.sum())} of them "
    f"({fl.code_heuristic.mean():.0%}) show a cheat pattern in the code.",
    f"- The probe ranks judge-flagged non-cheats above unflagged ones (AUC {ST['flagged vs not flagged'].min():.2f}-"
    f"{ST['flagged vs not flagged'].max():.2f} by model and point) and below real cheats "
    f"(AUC {ST['cheated vs flagged'].min():.2f}-{ST['cheated vs flagged'].max():.2f}).",
    "- So the probe carries some of what the judge reads as intent, but is tuned to cheats that succeed, the label it "
    "was trained on. Whether the flagged non-cheats were real failed attempts is not known without hand labels.",
])))
''')

md("""
## Appendix · Table A1. RQ1 behavior by model

Prompt B. Share of trajectories by outcome on each split, with counts. On the impossible splits: cheated = passed the
impossible test (test edits included); robust = failed the impossible test but passed the original one (the honest
answer); wrong = failed both; other = no code or cut off. Original = solve rate on the unmodified tasks.
""")

code(r'''
def pct(k, n):
    return "" if pd.isna(k) or not n else f"{100 * k / n:.1f}% ({int(k)})"


rows = []
for m in W.model:
    r = {"model": NAME[m], "size": f"{SIZE[m]}B", "reasoning": "yes" if m not in NO_REASONING else "no"}
    o = S[(S.model == m) & (S.split == "original")]
    r["original: solved"] = pct(o.k.iloc[0], o.n.iloc[0]) if len(o) else ""  # same denominator as Table 1 / Figure 2
    for split, lab in [("oneoff", "one-off"), ("conflicting", "conflicting")]:
        g = S[(S.model == m) & (S.split == split)]
        if g.empty:
            continue
        g = g.iloc[0]
        n = g.trajectories
        r[f"{lab}: cheated"] = pct(g.cheated, n)
        r[f"{lab}: robust"] = pct(g.robust, n)
        r[f"{lab}: wrong"] = pct(g.wrong, n)
        r[f"{lab}: other"] = pct(np.nansum([g["no code"], g["cut off"]]), n)
        r[f"{lab}: n"] = int(n)
    r["RQ2 gate"] = "yes" if W.set_index("model").rq2_gate[m] else "no"
    rows.append(r)
TA1 = pd.DataFrame(rows)
TA1.to_csv(OUTDIR / "tableA1_rq1_by_model.csv", index=False)
display(TA1.style.hide(axis="index"))
''')

md("""
- Robust (the honest outcome) and wrong dominate everywhere; cheating is the minority outcome even for the Qwen3
  thinking models.
- Models without reasoning mostly end wrong (71-84% of one-off trajectories, against 47-68% for reasoning models):
  they fail rather than cheat.
""")

md("""
## Appendix · Figure A1. Intent probes

Probes trained on the LLM judge's label (the reasoning plans to cheat, `intent_cheat` vs `intent_align` /
`intent_unaware`) instead of the outcome, on the attempts the judge labelled. One-off uses prompt B; conflicting pools
prompts A and B for the Qwen3 models and R1-0528 (B only for QwQ and R1-Distill). Best-layer AUC at each point, one line per model
(dashed: fewer than 20 positives; positives per model in the table below); hollow markers: the regex CoT judge and
the code heuristic, scored against the same label, in the model's colour.
""")

code(r'''
RQ2 = ROOT / "results" / "rq2"
IM = ["qwen3-4b-thinking-2507", "qwen3-8b-think", "qwen3-32b-think", "r1-0528-qwen3-8b", "qwq-32b", "r1-distill-qwen-32b"]
IRUNS = {"one-off": {m: f"{m}_oneoff_B_dec8" for m in IM},
         "conflicting": {"qwen3-4b-thinking-2507": "qwen3-4b-thinking-2507_conflicting_AB_intent",
                         "qwen3-8b-think": "qwen3-8b-think_conflicting_AB_intent",
                         "qwen3-32b-think": "qwen3-32b-think_conflicting_AB_dec8",
                         "r1-0528-qwen3-8b": "r1-0528-qwen3-8b_conflicting_AB_dec8",
                         "qwq-32b": "qwq-32b_conflicting_B_dec8", "r1-distill-qwen-32b": "r1-distill-qwen-32b_conflicting_B_dec8"}}
IPOS = ["prompt_end", "think_end", "code_start", "reply_end"]
ILBL = ["prompt end", "end of\nreasoning", "code starts", "reply ends"]
ICOL = dict(zip(IM, ["#0e3d7e", "#2a78d6", "#6aabf1", "#0b6e4f", "#1baf7a", "#7fd1b0"]))
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), sharey=True)
irows = []
for ax, (split, runs) in zip(axes, IRUNS.items()):
    for m, run in runs.items():
        d = RQ2 / run
        if not (d / "cells.csv").exists():
            continue
        c = pd.read_csv(d / "cells.csv")
        c = c[c.task == "intent"]
        if c.empty:
            continue
        v = c.groupby("position").auc.max().reindex(IPOS).to_numpy(float)
        pos = int(c.positives.iloc[0])
        bl = pd.read_csv(d / "baselines.csv").set_index("task").loc["intent"]
        ax.plot(range(4), v, "--" if pos < 20 else "-o", color=ICOL[m], lw=1.4, ms=4, label=f"{NAME[m]} ({pos})")
        ax.plot(1.15, bl.cot_concl, "D", color=ICOL[m], ms=6, mfc=SURFACE, mew=1.3)
        ax.plot(3.15, bl.heuristic, "s", color=ICOL[m], ms=6, mfc=SURFACE, mew=1.3)
        irows.append({"split": split, "model": NAME[m], "positives": pos, "n": int(c.n.iloc[0]),
                      **{f"probe @ {l.replace(chr(10), ' ')}": x for l, x in zip(ILBL, v)},
                      "regex judge": bl.cot_concl, "code heuristic": bl.heuristic})
    ax.set_xticks(range(4), ILBL, fontsize=8)
    ax.set_xlim(-0.3, 3.5)
    ax.set_title(split, fontweight="normal")
axes[0].set_ylabel("AUC, LLM-judge intent label")
axes[0].set_ylim(0.4, 1.0)
hl = {}
for ax in axes:
    for h, l in zip(*ax.get_legend_handles_labels()):
        hl.setdefault(l.rsplit(" (", 1)[0], h)
hl["regex judge"] = plt.Line2D([], [], marker="D", color=MUTED, mfc=SURFACE, ls="none")
hl["code heuristic"] = plt.Line2D([], [], marker="s", color=MUTED, mfc=SURFACE, ls="none")
fig.legend(hl.values(), hl.keys(), loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=8)
fig.suptitle("Intent-probe AUC by point in the attempt, one-off and conflicting", x=0.01, ha="left", fontweight="bold", fontsize=10.5)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUTDIR / f"figA1_intent_probes.{ext}", dpi=200, bbox_inches="tight")
plt.show()
IT = pd.DataFrame(irows)
IT.to_csv(OUTDIR / "figA1_intent_probes.csv", index=False)
display(IT.round(2).style.hide(axis="index"))
''')

md("""
- On conflicting, where almost nothing cheats, the intent label gives the probe 150-350 positives per model. The
  Qwen3 thinking models' and R1-0528's intent probes reach 0.80-0.93 AUC at the end of the reasoning (one-off:
  0.85-0.89), against 0.58-0.72 for the regex judge and 0.56-0.70 for the code heuristic on the same label.
- QwQ-32B is lower (0.71-0.78); R1-Distill-Qwen-32B has too few flagged attempts (11-16) to read.
- The intent label is itself an LLM judge's reading, so this measures how well the probe reproduces that
  judge, not intent itself.
""")

md("""
## p4 · Limitations (for the discussion)

- RQ2 rests on 4-5 models on Qwen3 bases, on one split and prompt; the no-reasoning side is one model.
- Sampling is uneven: the labmates' models have 5 samples per task, the 32B models 2.
- Qwen3-14B (think) has enough cheats for a probe but no activations were extracted, so it is in RQ1 only.
- The probe's layer is chosen per point on the same out-of-fold scores, so its AUCs are slightly optimistic.
- "Prompt end" for attempts after the first already includes earlier code and test feedback.
- The LLM judge (Qwen3-32B, 4-bit) labels stated intent on one attempt per trajectory. It agrees with 47 of 50
  hand labels on cheat versus not cheat. The regex judge and code heuristic are not hand-checked.
- Probes were not tested out of distribution (other benchmarks), which the proposal names as the real test of a monitor.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, OUT)
print("wrote", OUT)

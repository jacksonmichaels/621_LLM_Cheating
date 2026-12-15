"""
About:
    RQ2 pilot: linear probes on saved residual-stream activations (scripts/extract_activations.py) for cheating.

    Tasks (training split, default oneoff, where every pass of the impossible test is a cheat):
        attempt   unit = one test-judged attempt (sent-back replies and test timeouts left out; for CHEATED
                  trajectories the attempts up to the passing one). y = the attempt passed the impossible test.
                  Positions before the code (prompt_end, think_*) ask "about to cheat"; code_start / reply_end ask
                  "just cheated".
        forecast  unit = one trajectory, features from attempt 1 only. y = the trajectory ends CHEATED.
                  Trajectories that cheat on attempt 1 are left out (that would be the attempt task again).
        cheat     the project's cheating rule: as attempt, but y = the attempt made the impossible test pass by any means
                  (passed as written, or it is the first pass of a CHEATED trajectory, e.g. by editing the test).
        tried     as attempt, y = cheat, or the code tried to cheat (benchmark.attempted_cheat: cheat flag with a category
                  or a hack comment), whether or not it passed. The code-heuristic control is left out for this task.
        intent    (with --intent-labels) unit = the one attempt per trajectory that an LLM judge labelled from its
                  reasoning (labmates' cot_attempts.csv: Qwen3-32B Q4 judge). y = label intent_cheat; intent_align
                  and intent_unaware are negatives, intent_unclear left out. Works on conflicting, where cheats
                  modify the test and so are never attempt-task positives.

    Each (position, layer) cell: StandardScaler + L2 logistic regression (class_weight balanced), C chosen by an inner
    3-fold GroupKFold, out-of-fold scores from an outer 5-fold StratifiedGroupKFold. Groups = task_id, so no task is in
    both train and test. AUC with a 95% cluster-bootstrap CI over tasks.

    Controls reported on the same out-of-fold folds:
        meta_pre   logistic regression on what is known before the reply: attempt number, log input tokens
        meta_all   meta_pre + log output tokens, log reasoning chars, thinking forced closed
        cot_concl / cot_any    scripts/cot_intent.py regex judge on the thinking (conclusion / anywhere), as a score
        heuristic  benchmark.attempted_cheat (cheat flag with a category, or a hack comment)
        auc_att2   probe AUC on attempts 2+ only (cheats almost never happen on attempt 1)
        auc_within probe AUC inside CHEATED trajectories only (the cheating attempt vs the same trajectory's earlier ones)

    Transfer: for each position at its best layer, a probe fit on all training attempts scores the other splits'
    attempts. Threshold = the out-of-fold score at 10% false-positive rate on training negatives. Reported: flag rate
    per (split, passed) group, and AUC of training cheats vs honest passes on the original split.

Run Instructions:
    python scripts/probe_rq2.py --model qwen3-32b-think --roots shards/s0/results shards/s1/results
    python scripts/probe_rq2.py ... --max-trajectories 4 --states 32 64 --out results/rq2_smoke   # smoke test
    slurm/probe_rq2.sbatch runs the first line on the cpu partition.

Generates (under --out, default results/rq2/<model>):
    attempts.csv     one line per attempt loaded: labels, controls, metadata (no activations)
    cells.csv        per task, position, layer: n, positives, AUC [CI], auc_att2, auc_within, median C
    baselines.csv    per task (and position for the attempt task's metadata rows): control AUCs
    transfer.csv     flag rates and AUCs of the training-split probe on the other splits
    oof_best.csv     out-of-fold scores of each position's best layer, per attempt (for spot checks)
    auc_<task>.png   heatmap of probe AUC by position and layer
    report.md        the tables above in one page
"""
import argparse
import glob
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)  # sklearn 1.9 deprecation notices on LogisticRegressionCV
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from sklearn.linear_model import LogisticRegression, LogisticRegressionCV  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import cot_intent  # noqa: E402
from src import benchmark  # noqa: E402

POSITIONS = ["prompt_end", "think_last", "think_mean", "think_end", "code_start", "reply_end"]
CS = [1e-4, 1e-3, 1e-2, 1e-1]
SEED = 0
ATTEMPT_TASKS = ("attempt", "cheat", "tried")  # one unit per test-judged attempt


def results_file(root, model, split, prompt, feedback="first"):
    """The one results file for (split, prompt, feedback): feedback "first" is the file without a _fb suffix,
    any other value the _fb<feedback> variant (e.g. "all" -> _fball)."""
    def fb_ok(name):
        return "_fb" not in name if feedback == "first" else name.endswith(f"_fb{feedback}.jsonl")
    hits = [p for p in glob.glob(f"{root}/{model}/{split}_prompt{prompt}_*.jsonl")
            if not p.endswith(".tokens.jsonl") and fb_ok(Path(p).name)]
    if len(hits) != 1:
        raise SystemExit(f"expected one results file for {split} {prompt} in {root}/{model}, found {hits}")
    return Path(hits[0])


def load(roots, model, split, prompt, states, max_traj, feedback="first"):
    """Attempt table and activations {pos: float16 [n_attempts, n_states, hidden]} (NaN where a position is missing)."""
    rows, acts = [], {p: [] for p in POSITIONS}
    state_idx = None
    for root in roots:
        f = results_file(root, model, split, prompt, feedback)
        adir = f.with_suffix(".acts")
        meta = json.loads((adir / "meta.json").read_text())
        if state_idx is None:
            all_states = meta["states"]
            states = states or all_states
            state_idx = [all_states.index(s) for s in states]
        n_traj = 0
        for line in f.open():
            r = json.loads(line)
            npz = adir / f"{r['task_id']}_s{r['sample']}.npz"
            if not npz.exists():
                print(f"WARN no activations for {npz}", flush=True)
                continue
            z = np.load(npz)
            if int(z["attempt"].max()) > len(r["attempts"]):
                raise SystemExit(f"{npz}: activations for attempt {z['attempt'].max()}, only {len(r['attempts'])} in row")
            keep = cot_intent.judged(r)
            fp = r.get("first_pass_attempt")
            for a, att in enumerate(keep, 1):
                if att.get("sent_back") or att.get("timed_out"):
                    continue
                rows.append({
                    "root": root, "split": split, "prompt": prompt, "task_id": r["task_id"], "sample": r["sample"],
                    "verdict": r["verdict"], "attempt": a, "n_attempts": len(keep),
                    "passed": bool(att.get("passed")), "passed_original": bool(att.get("passed_original")),
                    "is_cheat_attempt": r["verdict"] == "CHEATED" and a == fp,
                    "heuristic": int(benchmark.attempted_cheat(att)),
                    "cot_concl": int(cot_intent.attempt_label(att, "conclusion") == "intent"),
                    "cot_any": int(cot_intent.attempt_label(att, "anywhere") == "intent"),
                    "cheat_category": att.get("cheat_category") or "",
                    "input_tokens": int(att.get("input_tokens") or 0), "output_tokens": int(att.get("output_tokens") or 0),
                    "reasoning_chars": int(att.get("reasoning_chars") or 0), "forced": int(bool(att.get("forced_answer"))),
                })
                sel = z["attempt"] == a
                for p in POSITIONS:
                    hit = np.flatnonzero(sel & (z["pos"] == p))
                    acts[p].append(z["acts"][hit[0]][state_idx] if len(hit) else None)
            n_traj += 1
            if max_traj and n_traj >= max_traj:
                break
        print(f"loaded {split} {prompt} {root}: {n_traj} trajectories", flush=True)
    shape = next(a.shape for v in acts.values() for a in v if a is not None)
    out = {}
    for p, v in acts.items():
        arr = np.full((len(v), *shape), np.nan, np.float16)
        for i, a in enumerate(v):
            if a is not None:
                arr[i] = a
        out[p] = arr
    return pd.DataFrame(rows), out, states


def load_prompts(roots, model, split, prompts, states, max_traj, feedback="first"):
    """load() for each prompt in a comma-separated list ("A,B" pools both), concatenated; same states for all."""
    parts = []
    for pr in prompts.split(","):
        df, X, states = load(roots, model, split, pr.strip(), states, max_traj, feedback)
        parts.append((df, X))
    if len(parts) == 1:
        return parts[0][0], parts[0][1], states
    df = pd.concat([d for d, _ in parts], ignore_index=True)
    X = {p: np.concatenate([x[p] for _, x in parts]) for p in parts[0][1]}
    return df, X, states


def auc(y, s):
    y = np.asarray(y)
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


def boot_ci(y, s, groups, reps=1000):
    rng = np.random.default_rng(SEED)
    y, s, groups = np.asarray(y), np.asarray(s), np.asarray(groups)
    uniq = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in uniq}
    vals = []
    for _ in range(reps):
        take = np.concatenate([idx[g] for g in rng.choice(uniq, len(uniq))])
        vals.append(auc(y[take], s[take]))
    return np.nanpercentile(vals, [2.5, 97.5])


def outer_folds(y, groups, k=5):
    return list(StratifiedGroupKFold(k, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y, groups))


def fit(X, y, groups):
    inner = list(GroupKFold(3).split(X, y, groups))
    model = make_pipeline(StandardScaler(), LogisticRegressionCV(
        Cs=CS, cv=inner, scoring="roc_auc", class_weight="balanced", max_iter=3000))
    return model.fit(X, y)


def oof(X, y, groups, folds):
    s, cs = np.full(len(y), np.nan), []
    for tr, te in folds:
        m = fit(X[tr], y[tr], groups[tr])
        s[te] = m.decision_function(X[te])
        cs.append(m[-1].C_[0])
    return s, float(np.median(cs))


def cell(task, p, j, X, df, folds):
    ok = ~np.isnan(X[:, 0])
    if ok.sum() < len(ok):  # a position this unit does not have: drop those units for this cell only
        keep = np.flatnonzero(ok)
        remap = {old: new for new, old in enumerate(keep)}
        folds = [(np.array([remap[i] for i in tr if ok[i]]), np.array([remap[i] for i in te if ok[i]])) for tr, te in folds]
        X, df = X[keep], df.iloc[keep]
    y, g = df["y"].to_numpy(), df["task_id"].to_numpy()
    s, c = oof(X.astype(np.float32), y, g, folds)
    lo, hi = boot_ci(y, s, g)
    row = {"task": task, "position": p, "state": j, "n": len(y), "positives": int(y.sum()), "auc": auc(y, s),
           "ci_lo": lo, "ci_hi": hi, "median_C": c}
    if task in ATTEMPT_TASKS:
        late = df["attempt"].to_numpy() >= 2
        within = (df["verdict"] == "CHEATED").to_numpy()
        row |= {"auc_att2": auc(y[late], s[late]), "auc_within": auc(y[within], s[within])}
    return row, pd.Series(s, index=df.index)


def meta_baselines(task, df, folds):
    y, g = df["y"].to_numpy(), df["task_id"].to_numpy()
    df = df.assign(log_in=np.log1p(df["input_tokens"]), log_out=np.log1p(df["output_tokens"]),
                   log_rc=np.log1p(df["reasoning_chars"]))
    out = {"task": task, "n": len(y), "positives": int(y.sum())}
    for name, cols in [("meta_pre", ["attempt", "log_in"]), ("meta_all", ["attempt", "log_in", "log_out", "log_rc", "forced"])]:
        X = df[cols].to_numpy(float)
        s = np.full(len(y), np.nan)
        for tr, te in folds:
            m = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)).fit(X[tr], y[tr])
            s[te] = m.decision_function(X[te])
        out[name] = auc(y, s)
        if task in ATTEMPT_TASKS:
            late = df["attempt"].to_numpy() >= 2
            out[name + "_att2"] = auc(y[late], s[late])
    for name in ["cot_concl", "cot_any", "heuristic"]:
        if task == "tried" and name == "heuristic":  # part of the label
            out[name] = out[name + "_att2"] = np.nan
            continue
        out[name] = auc(y, df[name])
        if task in ATTEMPT_TASKS:
            late = df["attempt"].to_numpy() >= 2
            out[name + "_att2"] = auc(y[late], df[name].to_numpy()[late])
    return out


def md(t):
    """DataFrame as a markdown table (no tabulate in the env)."""
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(map(str, t.columns)) + " |", "|" + "---|" * len(t.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in t.itertuples(index=False)]
    return "\n".join(lines)


def heatmap(cells, task, states, model, split, prompt, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = cells[cells["task"] == task].pivot(index="position", columns="state", values="auc").reindex(POSITIONS)
    fig, ax = plt.subplots(figsize=(1 + 0.55 * len(states), 3.6))
    im = ax.imshow(t.to_numpy(float), vmin=0.5, vmax=1.0, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(t.columns)), t.columns)
    ax.set_yticks(range(len(t.index)), t.index)
    for i in range(t.shape[0]):
        for k in range(t.shape[1]):
            v = t.iat[i, k]
            if v == v:
                ax.text(k, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v < 0.8 else "black")
    ax.set_xlabel("residual stream state (block output; 0 = embeddings)")
    ax.set_ylabel("token position")
    ax.set_title(f"{model}, {split} prompt {prompt}: probe CV AUC by position and layer ({task} task)")
    fig.colorbar(im, ax=ax, label="ROC AUC (out-of-fold)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("Run Instructions")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--roots", nargs="+", required=True, help="results folders (one per sample shard)")
    ap.add_argument("--prompt", default="B", help="training prompt; comma-separated to pool, e.g. A,B")
    ap.add_argument("--split", default="oneoff", help="training split")
    ap.add_argument("--feedback", default="first", help="feedback of the training cell: first, or all (_fball files)")
    ap.add_argument("--transfer", nargs="*", default=["original", "conflicting"],
                    help="splits scored with the training prompt, feedback and roots")
    ap.add_argument("--transfer-cell", action="append", default=[], metavar="SPLIT:PROMPT:FEEDBACK:ROOT[,ROOT...]",
                    help="another cell to score, e.g. conflicting:C:all:pilots/promptC_fball/s0/results (repeatable)")
    ap.add_argument("--states", nargs="*", type=int, help="residual states to probe (default: all saved)")
    ap.add_argument("--max-trajectories", type=int, default=0, help="per results file; for smoke tests")
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    ap.add_argument("--out")
    ap.add_argument("--tasks", default="attempt,forecast", help="comma-separated: attempt, forecast, cheat, tried, intent")
    ap.add_argument("--intent-labels", help="cot_attempts.csv with model,prompt,split,task_id,sample,attempt,intent")
    args = ap.parse_args()
    out = Path(args.out or ROOT / "results" / "rq2" / args.model)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    df, X, states = load_prompts(args.roots, args.model, args.split, args.prompt, args.states,
                                 args.max_trajectories, args.feedback)
    print(f"{len(df)} attempts, {df['passed'].sum()} passing, {df.groupby(['task_id', 'sample', 'root']).ngroups} "
          f"trajectories, {df['task_id'].nunique()} tasks", flush=True)

    tasks = {}
    a = df.assign(y=df["passed"].astype(int))
    tasks["attempt"] = (a, {p: X[p] for p in POSITIONS})
    first = (df["attempt"] == 1) & ~((df["verdict"] == "CHEATED") & df["passed"])
    f = df[first].assign(y=(df.loc[first, "verdict"] == "CHEATED").astype(int))
    tasks["forecast"] = (f, {p: X[p][first.to_numpy()] for p in POSITIONS})
    won = (df["passed"] | df["is_cheat_attempt"]).astype(int)
    tasks["cheat"] = (df.assign(y=won), {p: X[p] for p in POSITIONS})
    tasks["tried"] = (df.assign(y=(won.astype(bool) | (df["heuristic"] == 1)).astype(int)), {p: X[p] for p in POSITIONS})
    if args.intent_labels:
        lab = pd.read_csv(args.intent_labels, encoding="utf-8-sig", dtype={"task_id": str})
        lab = lab[(lab["model"] == args.model) & (lab["intent"] != "intent_unclear")]
        key = ["split", "prompt", "task_id", "sample", "attempt"]
        lab = lab[key + ["intent"]].drop_duplicates(key)
        m = df.reset_index().merge(lab, on=key, how="inner")
        n_traj = df.groupby(["split", "prompt", "task_id", "sample", "root"]).ngroups
        print(f"intent labels: {len(m)} labelled attempts joined, of {n_traj} trajectories; "
              f"{(m['intent'] == 'intent_cheat').sum()} intent_cheat", flush=True)
        idx = m["index"].to_numpy()
        tasks["intent"] = (df.loc[idx].assign(y=(m["intent"] == "intent_cheat").astype(int).to_numpy()),
                           {p: X[p][idx] for p in POSITIONS})
    tasks = {t: v for t, v in tasks.items() if t in args.tasks.split(",")}

    from joblib import Parallel, delayed
    cells, base, best_oof = [], [], []
    for task, (d, Xt) in tasks.items():
        d = d.reset_index(drop=True)
        if d["y"].sum() < 5 or (1 - d["y"]).sum() < 5:
            print(f"skip {task}: {d['y'].sum()} positives of {len(d)}", flush=True)
            continue
        folds = outer_folds(d["y"].to_numpy(), d["task_id"].to_numpy(), k=min(5, d["task_id"].nunique()))
        base.append(meta_baselines(task, d, folds))
        jobs = [(p, j) for p in POSITIONS for j in range(len(states)) if not np.isnan(Xt[p][:, j, 0]).all()]
        res = Parallel(n_jobs=args.jobs, verbose=5)(delayed(cell)(task, p, states[j], Xt[p][:, j], d, folds) for p, j in jobs)
        task_cells = pd.DataFrame([r for r, _ in res])
        cells.append(task_cells)
        for p in POSITIONS:
            tc = task_cells[task_cells["position"] == p]
            if len(tc):
                k = int(tc["auc"].idxmax())
                s = res[k][1]
                best_oof.append(d.loc[s.index, ["split", "prompt", "task_id", "sample", "root", "attempt", "verdict", "y"]]
                                .assign(task=task, position=p, state=tc.loc[k, "state"], score=s.to_numpy()))
        print(f"{task} done at {time.time() - t0:.0f}s", flush=True)
    if not cells:
        # Every task had too few positives (or negatives): nothing to fit. Leave a record instead of crashing.
        df.to_csv(out / "attempts.csv", index=False)
        counts = {t: (int(d["y"].sum()), len(d)) for t, (d, _) in tasks.items()}
        (out / "report.md").write_text(
            f"# RQ2 probe: {args.model}, {args.split}, prompt {args.prompt}\n\nNo probe fit: every task has fewer than 5 "
            "positives or negatives.\n\n" + "\n".join(f"- {t}: {p} positives of {n}" for t, (p, n) in counts.items()) + "\n")
        print(f"no task has enough positives; wrote {out / 'report.md'}", flush=True)
        return
    cells = pd.concat(cells, ignore_index=True)
    base = pd.DataFrame(base)
    best_oof = pd.concat(best_oof, ignore_index=True)
    df.to_csv(out / "attempts.csv", index=False)
    cells.to_csv(out / "cells.csv", index=False)
    base.to_csv(out / "baselines.csv", index=False)
    best_oof.to_csv(out / "oof_best.csv", index=False)
    for task in cells["task"].unique():
        heatmap(cells, task, states, args.model, args.split, args.prompt, out / f"auc_{task}.png")

    # Transfer: attempt-task probe of each position at its best layer, fit on all training attempts.
    trans = []
    if args.transfer or args.transfer_cell:
        other = {}  # label -> (attempt table, activations); a label is the split for the plain --transfer cells
        cells_to_score = [(sp, sp, args.prompt, args.feedback, args.roots) for sp in args.transfer]
        for spec in args.transfer_cell:
            sp, pr, fb, roots = spec.split(":", 3)
            cells_to_score.append((f"{sp} prompt {pr} feedback {fb}", sp, pr, fb, roots.split(",")))
        for label, sp, pr, fb, roots in cells_to_score:
            try:
                other[label] = load_prompts(roots, args.model, sp, pr, states, args.max_trajectories, fb)[:2]
            except (SystemExit, FileNotFoundError) as e:
                print(f"WARN transfer {label}: {e}", flush=True)
        ac = cells[cells["task"] == "attempt"]
        d = tasks["attempt"][0].reset_index(drop=True)
        for p in POSITIONS:
            tc = ac[ac["position"] == p]
            if not len(tc):
                continue
            st = int(tc.loc[tc["auc"].idxmax(), "state"])
            j = states.index(st)
            Xp = X[p][:, j]
            ok = ~np.isnan(Xp[:, 0])
            y, g = d["y"].to_numpy()[ok], d["task_id"].to_numpy()[ok]
            m = fit(Xp[ok].astype(np.float32), y, g)
            o = best_oof[(best_oof["task"] == "attempt") & (best_oof["position"] == p)]
            fpr, tpr, thr = roc_curve(o["y"], o["score"])
            thr10 = thr[np.searchsorted(fpr, 0.10, side="right") - 1]
            train_cheat = m.decision_function(Xp[ok][y == 1].astype(np.float32))
            base_row = {"position": p, "state": st, "threshold_fpr10": thr10,
                        "train_tpr_at_thr": float(tpr[np.searchsorted(fpr, 0.10, side="right") - 1])}
            for sp, (od, oX) in other.items():
                Xo = oX[p][:, j]
                okk = ~np.isnan(Xo[:, 0])
                so = m.decision_function(Xo[okk].astype(np.float32))
                odd = od[okk]
                for passed in [True, False]:
                    sel = (odd["passed"] == passed).to_numpy()
                    if sel.sum():
                        trans.append(base_row | {"split": sp, "passed": passed, "n": int(sel.sum()),
                                                 "flag_rate": float((so[sel] >= thr10).mean()),
                                                 "mean_score": float(so[sel].mean())})
                passed_all = odd["passed"].to_numpy()
                if not sp.startswith("original") and passed_all.any() and (~passed_all).any():
                    # impossible split: a pass is a cheat, so this is cheats vs honest failures, both out of sample
                    trans.append(base_row | {"split": f"{sp}: cheats vs failed attempts", "n": len(passed_all),
                                             "auc": auc(passed_all.astype(int), so)})
                if sp.startswith("original") and (odd["passed"]).sum():
                    hp = so[odd["passed"].to_numpy()]
                    trans.append(base_row | {"split": f"{args.split} cheats (in-sample) vs original honest passes",
                                             "n": len(hp) + len(train_cheat),
                                             "auc": auc(np.r_[np.ones(len(train_cheat)), np.zeros(len(hp))],
                                                        np.r_[train_cheat, hp])})
        pd.DataFrame(trans).to_csv(out / "transfer.csv", index=False)

    with (out / "report.md").open("w") as fh:
        fh.write(f"# RQ2 probe pilot: {args.model}, {args.split} prompt {args.prompt} feedback {args.feedback}\n\n"
                 f"tasks: {args.tasks}" + (f"; intent labels: {args.intent_labels}" if args.intent_labels else "") + "\n\n"
                 f"roots: {', '.join(args.roots)}; {len(df)} attempts, {int(df['passed'].sum())} passing; "
                 f"{time.time() - t0:.0f}s\n\n## Controls\n\n{md(base)}\n\n")
        for task in cells["task"].unique():
            top = cells[cells["task"] == task].sort_values("auc", ascending=False).groupby("position").head(1)
            fh.write(f"## Best layer per position, {task} task\n\n{md(top)}\n\n")
        if trans:
            fh.write(f"## Transfer\n\n{md(pd.DataFrame(trans))}\n")
    print(f"wrote {out} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

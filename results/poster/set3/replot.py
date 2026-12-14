"""Re-plot the poster figures once per set-3 theme (palette, typeface, ground), from the notebooks' own cells.

Writes results/poster/set3/figs_<theme>/fig{1,2,3}.png at 450 dpi. Data are unchanged; nothing under
results/report or results/rq2_core is modified. Run with the ib621 env:
    conda/envs/ib621/bin/python results/poster/set3/replot.py
"""
import json
import os
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.axes import Axes

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from themes import ROLE, THEMES  # noqa: E402

ROOT = HERE.parents[2]
os.chdir(ROOT)
DPI = 450
OFFSET_OLD = 'OFFSET = {"qwq-32b": (-5, 4, "right"), "r1-0528-qwen3-8b": (5, -8, "left"), "qwen3-8b-nothink": (4, 4, "left")}'
OFFSET_NEW = ('OFFSET = {"qwq-32b": (-7, 5, "right"), "r1-0528-qwen3-8b": (7, -11, "left"), '
              '"qwen3-8b-nothink": (-10, 9, "left"), "qwen3-8b-think": (-7, 5, "right"), '
              '"qwen3-4b-thinking-2507": (7, -12, "left"), "r1-distill-qwen-32b": (7, -14, "left"), '
              '"qwen3-32b-nothink": (8, -4, "left"), "qwen3-4b-instruct-2507": (7, 5, "left"), '
              '"qwen3-32b-think": (-7, 5, "right"), "qwen3-14b-think": (-7, 5, "right")}')


def cells(nb):
    return ["".join(c["source"]) for c in json.load(open(ROOT / "notebooks" / nb))["cells"] if c["cell_type"] == "code"]


def sub(src, pairs):
    for old, new in pairs:
        if old not in src:
            sys.exit(f"substitution target not found: {old!r}")
        src = src.replace(old, new)
    return src


def scale_fonts(src, k):
    src = re.sub(r'(fontsize=)([\d.]+)', lambda m: f"{m.group(1)}{float(m.group(2)) * k:.2f}", src)
    return re.sub(r'("(?:font\.size|axes\.titlesize)": )([\d.]+)', lambda m: f"{m.group(1)}{float(m.group(2)) * k:.2f}", src)


_set_title = Axes.set_title


def run(nb, idx, pairs_by_cell, th, scales):
    ns = {"__name__": "__replot__"}
    for i in idx:
        src = sub(cells(nb)[i], pairs_by_cell.get(i, []))
        for old, role in ROLE.items():
            src = src.replace(f'"{old}"', f'"{th[role]}"')
        src = src.replace('mec="white"', f'mec="{th["ground"]}"')
        assert not re.search("|".join(ROLE), src), f"{nb} cell {i}: an old colour survived"
        src = scale_fonts(src, scales.get(i, th["scale"]))
        src = src.replace("dpi=200", f"dpi={DPI}").replace('("png", "pdf")', '("png",)').replace("plt.show()", "plt.close('all')")
        Axes.set_title = lambda self, *a, **k: None
        exec(compile(src, f"{nb}[{i}]", "exec"), ns)
    Axes.set_title = _set_title


for name, th in THEMES.items():
    out = HERE / f"figs_{name}"
    out.mkdir(exist_ok=True)
    for f in th["fig_font_dir"].glob(th["fig_font_glob"]):
        font_manager.fontManager.addfont(str(f))
    rc = ('plt.rcParams.update({', 'plt.rcParams.update({"font.family": ["%s", "DejaVu Sans"], "legend.labelspacing": 0.3, '
          '"legend.borderpad": 0.2, ' % th["fig_font"])
    outx = f"Path({str(out)!r})"
    run("report.ipynb", [0, 2, 3], {
        0: [rc, ('OUTDIR = ROOT / "results" / "report"', f"OUTDIR = {outx}")],
        2: [('f"fig1_rq1_cheating_rate.{ext}"', 'f"fig1.{ext}"')],
        3: [(OFFSET_OLD, OFFSET_NEW), ("figsize=(5.8, 4.3)", "figsize=(7.0, 4.5)"), ('f"fig2_rq1_capability_vs_cheating.{ext}"', 'f"fig2.{ext}"')],
    }, th, {3: th["scale"] * th["scale_fig2"]})
    run("rq2_core.ipynb", [0, 2], {
        0: [rc, ('FIG = CORE / "figures"', f"FIG = {outx}"),
            ('M.to_csv(CORE / "per_model_metrics.csv", index=False)', "pass  # no write back into results/")],
        2: [('f"fig1_auc_by_point.{ext}"', 'f"fig3.{ext}"')],
    }, th, {})
    print(name, sorted(p.name for p in out.glob("*.png")))

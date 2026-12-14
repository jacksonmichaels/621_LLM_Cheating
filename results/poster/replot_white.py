"""Re-plot the poster figures from the notebooks' own figure cells, restyled for the poster.

Runs selected code cells of notebooks/report.ipynb and notebooks/rq2_core.ipynb with these changes only:
  - white background (#fcfcfb -> #ffffff)
  - Source Sans Pro (the poster typeface; OTFs from TeX Live) with fonts scaled by FONT_SCALE
  - no in-figure titles for Figs 1-3 (the poster captions carry them); Fig 4 / A1 keep their panel titles
  - 450 dpi PNG only, written to results/poster/figs_white/
Data and colours are unchanged; nothing under results/report or results/rq2_core is modified.

Run from anywhere with the ib621 env (the env the notebooks are executed in):
    conda/envs/ib621/bin/python results/poster/replot_white.py
"""
import json
import os
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.axes import Axes

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "poster" / "figs_white"
OUT.mkdir(parents=True, exist_ok=True)
os.chdir(ROOT)

FONT_DIR = Path("/modules/spack/packages/linux-ubuntu24.04-x86_64_v3/gcc-13.2.0/"
                "texlive-20240312-qw2ptvpu7hot7pjz667zpg2dcowfn3sq/texmf-dist/fonts/opentype/adobe/sourcesanspro")
for f in FONT_DIR.glob("SourceSansPro-*.otf"):
    font_manager.fontManager.addfont(str(f))
FONT_RC = '"font.family": "Source Sans Pro", "legend.labelspacing": 0.25, "legend.borderpad": 0.2, '

DPI = 450
FONT_SCALE = 1.2   # Source Sans is narrower than DejaVu Sans, so 1.2x keeps the original text widths


def cells(nb):
    return ["".join(c["source"]) for c in json.load(open(ROOT / "notebooks" / nb))["cells"] if c["cell_type"] == "code"]


def sub(src, pairs):
    for old, new in pairs:
        if old not in src:
            sys.exit(f"substitution target not found: {old!r}")
        src = src.replace(old, new)
    return src


def scale_fonts(src):
    src = re.sub(r'(fontsize=)([\d.]+)', lambda m: f"{m.group(1)}{float(m.group(2)) * FONT_SCALE:.2f}", src)
    src = re.sub(r'("(?:font\.size|axes\.titlesize)": )([\d.]+)',
                 lambda m: f"{m.group(1)}{float(m.group(2)) * FONT_SCALE:.2f}", src)
    return src


WHITE = ('"#fcfcfb"', '"#ffffff"')
RC = ('plt.rcParams.update({', 'plt.rcParams.update({' + FONT_RC)
OUT_EXPR = f'Path({str(OUT)!r})'
_set_title = Axes.set_title


def run(nb, idx, pairs_by_cell, untitled=()):
    ns = {"__name__": "__replot__"}
    for i in idx:
        src = sub(cells(nb)[i], pairs_by_cell.get(i, []))
        src = scale_fonts(src).replace("dpi=200", f"dpi={DPI}").replace('("png", "pdf")', '("png",)')
        src = src.replace("plt.show()", "plt.close('all')")
        assert "#fcfcfb" not in src, f"{nb} cell {i} still has the old surface colour"
        Axes.set_title = (lambda self, *a, **k: None) if i in untitled else _set_title
        exec(compile(src, f"{nb}[{i}]", "exec"), ns)
    Axes.set_title = _set_title


# report.ipynb: 0 setup, 2 fig1, 3 fig2, 7 fig4, 9 figA1
run("report.ipynb", [0, 2, 3, 7, 9], {
    0: [WHITE, RC, ('OUTDIR = ROOT / "results" / "report"', f"OUTDIR = {OUT_EXPR}")],
    # label offsets retuned for the poster font so no two model names overlap
    3: [('OFFSET = {"qwq-32b": (-5, 4, "right"), "r1-0528-qwen3-8b": (5, -8, "left"), "qwen3-8b-nothink": (4, 4, "left")}',
         'OFFSET = {"qwq-32b": (-6, 4, "right"), "r1-0528-qwen3-8b": (6, -9, "left"), "qwen3-8b-nothink": (5, 4, "left"), '
         '"qwen3-8b-think": (-6, 4, "right"), "qwen3-4b-thinking-2507": (6, -9, "left"), '
         '"r1-distill-qwen-32b": (6, -11, "left")}')],
}, untitled=(2, 3))

# rq2_core.ipynb: 0 setup (drop its metrics CSV write), 2 the AUC-by-point figure
run("rq2_core.ipynb", [0, 2], {
    0: [WHITE, RC, ('FIG = CORE / "figures"', f"FIG = {OUT_EXPR}"),
        ('M.to_csv(CORE / "per_model_metrics.csv", index=False)', "pass  # no write back into results/")],
    2: [('f"fig1_auc_by_point.{ext}"', 'f"fig3_rq2_auc_by_point.{ext}"')],
}, untitled=(2,))

for p in sorted(OUT.glob("*.png")):
    print(p.name, p.stat().st_size)

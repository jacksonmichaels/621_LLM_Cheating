# Poster files

48 x 36 in landscape posters for the project, as draw.io files (open at app.diagrams.net or in the desktop app).
Every number on them comes from `results/report/REPORT.md`.

| Folder | What is in it |
|---|---|
| `set3/` | `night.drawio` (dark, IBM Plex) and `broadsheet.drawio` (white, Playfair Display + Libre Franklin), each with re-plotted figures in `figs_<theme>/` |
| `set2/` | Three plain white designs in Source Sans: `1_two_halves`, `2_three_columns`, `3_figure_row` |
| `vA_*` to `vD_*`, `poster.drawio` | Earlier, wordier drafts |
| `figs_white/` | White-background figures used by `set2` and the drafts |
| `_tables/` | LaTeX-rendered tables and the QR code |

Each `.drawio` has a `.png` beside it. The PNG is a rough preview, not draw.io's own rendering.

## Editing

Copy a `.drawio` file before editing it by hand: re-running a `build.py` overwrites its outputs.
Fonts load from Google Fonts in the web app. For the desktop app install Source Sans 3 (set2), or IBM Plex Sans,
IBM Plex Sans Condensed, IBM Plex Mono, Playfair Display and Libre Franklin (set3).

`set3/` holds the final designs. Their header still has the course line in square brackets; `set2` also has an empty logo
box and two `[add citation]` placeholders.
The QR code points at the GitHub repository; scan it once before printing.

## Rebuilding

From the repository root. The builders need Python with Pillow, plus `pdflatex` and `gs` for the tables
(the TeX Live path in `posterlib.py` is the one on Unity; cached tables in `_tables/` are reused if unchanged).
The re-plot scripts need the project's notebook environment (pandas, matplotlib) and read only
`results/summary_all.csv` and `results/rq2_core/`.

    python results/poster/replot_white.py      # figures for set2
    python results/poster/set3/replot.py       # figures for set3
    python results/poster/set2/build.py
    python results/poster/set3/build.py
    python results/poster/set3/preview.py results/poster/set3/night.drawio 0.42

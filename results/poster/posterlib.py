"""Shared pieces for the poster variants: one typeface, LaTeX-rendered tables, image embedding.

Typeface: Source Sans everywhere.
  - draw.io text: FONT_STYLE below (Source Sans 3 loaded from Google Fonts; install the font locally to
    use the desktop app offline).
  - figures: results/poster/replot_white.py registers the Source Sans Pro OTFs from TeX Live with matplotlib.
  - tables: pdflatex with the sourcesanspro package, rendered to PNG at true poster size.

Units: draw.io page units are 100 per inch, so 1 px of fontSize = 0.72 pt and a W-unit-wide box is W/100 in.
Python stdlib only.
"""
import base64
import hashlib
import os
import struct
import subprocess
from pathlib import Path

POSTER = Path(__file__).resolve().parent
FIGS = POSTER / "figs_white"
CACHE = POSTER / "_tables"

TEXLIVE = Path("/modules/spack/packages/linux-ubuntu24.04-x86_64_v3/gcc-13.2.0/"
               "texlive-20240312-qw2ptvpu7hot7pjz667zpg2dcowfn3sq")
TEXBIN = TEXLIVE / "bin/x86_64-linux"
FONT_DIR = TEXLIVE / "texmf-dist/fonts/opentype/adobe/sourcesanspro"

FONT = "Source Sans 3"
FONT_STYLE = ("fontFamily=Source Sans 3;"
              "fontSource=https%3A%2F%2Ffonts.googleapis.com%2Fcss%3Ffamily%3DSource%2BSans%2B3%3A400%2C400i%2C600%2C700;")
MONO_STYLE = ("fontFamily=Source Code Pro;"
              "fontSource=https%3A%2F%2Ffonts.googleapis.com%2Fcss%3Ffamily%3DSource%2BCode%2BPro%3A400%2C600;")

INK = "#111111"       # body text
GREY = "#555555"      # captions, secondary text
RULE = "#111111"      # rules
MAROON = "#881C1C"    # UMass maroon, the only accent

TABLE_DPI = 400


def png_size(p):
    d = Path(p).read_bytes()[:24]
    return struct.unpack(">II", d[16:24])


def image_style(p):
    """draw.io style for an embedded PNG (base64 data URI)."""
    b64 = base64.b64encode(Path(p).read_bytes()).decode()
    return f"shape=image;imageAspect=1;aspect=fixed;verticalLabelPosition=bottom;verticalAlign=top;image=data:image/png,{b64};"


def fig_height(p, width):
    pw, ph = png_size(p)
    return round(width * ph / pw)


_TEX = r"""\documentclass[border=0pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage[default,semibold]{sourcesanspro}
\usepackage{booktabs,tabularx,array,xcolor}
\renewcommand{\arraystretch}{%(stretch)s}
\setlength{\tabcolsep}{%(colsep)spt}
\setlength{\heavyrulewidth}{%(heavy)spt}
\setlength{\lightrulewidth}{%(light)spt}
\setlength{\cmidrulewidth}{%(light)spt}
\newcolumntype{L}{>{\raggedright\arraybackslash}X}
\newcolumntype{R}{>{\raggedleft\arraybackslash}X}
\begin{document}%%
\fontsize{%(pt).2f}{%(lead).2f}\selectfont%%
%(body)s%%
\end{document}
"""


def latex_table(body, width, font_px=32, name=None, stretch=1.25):
    """Render a LaTeX table at true poster size and return (png_path, width_units, height_units).

    body     LaTeX for the table. Use  \\begin{tabularx}{\\tablewidth}{...} ... \\end{tabularx}  to fill
             `width` exactly (column types L and R are ragged X columns), or a plain tabular for natural
             width. booktabs rules (\\toprule \\midrule \\bottomrule \\cmidrule) are available.
             Escape % as \\% and use $<$, $\\times$, -- for an en dash.
    width    target width in draw.io units (the value of \\tablewidth).
    font_px  text size in draw.io px, matching the poster's body text.
    Place the result with image_style(png) at exactly the returned width and height.
    """
    CACHE.mkdir(exist_ok=True)
    pt = font_px * 0.72
    src = _TEX % dict(pt=pt, lead=pt * 1.2, stretch=stretch, colsep=f"{pt * 0.45:.1f}",
                      heavy=f"{pt * 0.09:.2f}", light=f"{pt * 0.05:.2f}",
                      body="\\newlength{\\tablewidth}\\setlength{\\tablewidth}{%.3fin}%%\n" % (width / 100) + body.strip())
    key = hashlib.md5((src + str(TABLE_DPI)).encode()).hexdigest()[:10]
    stem = f"{name or 'table'}_{key}"
    png = CACHE / f"{stem}.png"
    if not png.exists():
        (CACHE / f"{stem}.tex").write_text(src)
        env = dict(os.environ, PATH=f"{TEXBIN}:{os.environ['PATH']}")
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"],
                           cwd=CACHE, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"pdflatex failed for {stem}.tex:\n" + r.stdout[-1500:])
        subprocess.run(["gs", "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=png16m", f"-r{TABLE_DPI}",
                        "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4", f"-sOutputFile={stem}.png", f"{stem}.pdf"],
                       cwd=CACHE, check=True)
        for ext in ("aux", "log"):
            (CACHE / f"{stem}.{ext}").unlink(missing_ok=True)
    pw, ph = png_size(png)
    return png, round(pw * 100 / TABLE_DPI), round(ph * 100 / TABLE_DPI)


REPO_URL = "https://github.com/jacksonmichaels/621_LLM_Cheating"


def qr_png(url=REPO_URL, name="qr_repo"):
    """QR code for `url`, rendered locally with the LaTeX qrcode package. Returns the PNG path (square)."""
    CACHE.mkdir(exist_ok=True)
    png = CACHE / f"{name}.png"
    src = ("\\documentclass[border=0pt]{standalone}\n\\usepackage{qrcode}\n\\begin{document}\n"
           "\\qrcode[height=2in,level=M,nolink]{%s}\n\\end{document}\n" % url.replace("_", "\\_"))
    tex = CACHE / f"{name}.tex"
    if not png.exists() or not tex.exists() or tex.read_text() != src:
        tex.write_text(src)
        env = dict(os.environ, PATH=f"{TEXBIN}:{os.environ['PATH']}")
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name],
                           cwd=CACHE, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("pdflatex failed for the QR code:\n" + r.stdout[-1500:])
        subprocess.run(["gs", "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=pnggray", "-r600",
                        f"-sOutputFile={name}.png", f"{name}.pdf"], cwd=CACHE, check=True)
        for ext in ("aux", "log"):
            (CACHE / f"{name}.{ext}").unlink(missing_ok=True)
    return png

AUTHORS = "Abhishek Mishra, Jackson Michaels, Shreya Sharma"
AFFILIATION = "University of Massachusetts Amherst"
COURSE = "[COMPSCI 621, Fall 2026]"   # placeholder: confirm the course line
TITLE = "Cheating on impossible coding tasks: who cheats, why, and can we see it coming?"

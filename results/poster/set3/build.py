"""Two poster designs with their own palette, typefaces, figures and page structure (48 x 36 in, draw.io).

  night.drawio        dark ground, IBM Plex; title rail on the left, one row per research question
  broadsheet.drawio   white ground, Playfair Display + Libre Franklin; newspaper front page on a six-column grid

Figures come from set3/replot.py (one set per theme). Run (needs PIL):
    ~/.conda/envs/abr_env/bin/python results/poster/set3/build.py
Re-running overwrites the .drawio files, so copy one before editing it by hand.
All numbers come from notebooks/report.ipynb.
"""
import hashlib
import html
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote

from PIL import ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import posterlib as P  # noqa: E402
from themes import FONT_FILES, THEMES  # noqa: E402

W, H, M = 4800, 3600, 120
BOTTOM = H - M
CACHE = HERE / "_tables"
REPO_TEXT = "github.com/jacksonmichaels/621_LLM_Cheating"
WORD_MIN, WORD_MAX = 380, 620
WEIGHTS = {"Playfair Display": "400,400i,700,700i,900"}

_fonts = {}


def _font(family, style, size):
    k = (family, style, size)
    if k not in _fonts:
        _fonts[k] = ImageFont.truetype(str(FONT_FILES[family][style]), size)
    return _fonts[k]


def fstyle(family):
    url = "https://fonts.googleapis.com/css?family=" + family.replace(" ", "+") + ":" + WEIGHTS.get(family, "400,400i,700,700i")
    return f"fontFamily={family};fontSource={quote(url, safe='')};"


def plain(s):
    return html.unescape(re.sub(r"<[^>]+>", "", s.replace("<br>", "\n")))


def n_lines(s, family, style, size, width):
    f, n = _font(family, style, size), 0
    for para in plain(s).split("\n"):
        cur = ""
        for word in para.split(" "):
            t = (cur + " " + word).strip()
            if f.getlength(t) <= width * 0.97 or not cur:
                cur = t
            else:
                n, cur = n + 1, word
        n += 1
    return n


def fit_size(s, family, style, width):
    """Largest font size at which s fits on one line of `width`."""
    return int(width * 0.90 / _font(family, style, 100).getlength(plain(s)) * 100)


_TEX = r"""\documentclass[border=0pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
%(fontpkg)s
\usepackage{booktabs,tabularx,array,xcolor,colortbl}
\renewcommand{\arraystretch}{1.3}
\setlength{\tabcolsep}{%(colsep)spt}
\setlength{\heavyrulewidth}{%(heavy)spt}
\setlength{\lightrulewidth}{%(light)spt}
\newcolumntype{L}{>{\raggedright\arraybackslash}X}
\definecolor{ink}{HTML}{%(ink)s}
\definecolor{rule}{HTML}{%(rule)s}
\definecolor{acc}{HTML}{%(acc)s}
\begin{document}%%
\color{ink}\arrayrulecolor{rule}\fontsize{%(pt).2f}{%(lead).2f}\selectfont%%
\newlength{\tablewidth}\setlength{\tablewidth}{%(win).3fin}%%
%(body)s%%
\end{document}
"""


def latex_table(body, width, font_px, name, th, rule):
    """LaTeX table in the theme's typeface and colours on a transparent ground: (png, w_units, h_units)."""
    CACHE.mkdir(exist_ok=True)
    pt = font_px * 0.72
    src = _TEX % dict(fontpkg=th["tex_font"], pt=pt, lead=pt * 1.2, colsep=f"{pt * 0.45:.1f}", heavy=f"{pt * 0.09:.2f}",
                      light=f"{pt * 0.05:.2f}", ink=th["ink"][1:], rule=rule[1:], acc=th["primary"][1:],
                      win=width / 100, body=body.strip())
    stem = f"{name}_{hashlib.md5(src.encode()).hexdigest()[:10]}"
    png = CACHE / f"{stem}.png"
    if not png.exists():
        (CACHE / f"{stem}.tex").write_text(src)
        env = dict(os.environ, PATH=f"{P.TEXBIN}:{os.environ['PATH']}")
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"],
                           cwd=CACHE, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"pdflatex failed for {stem}.tex:\n" + r.stdout[-1500:])
        subprocess.run(["gs", "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=pngalpha", f"-r{P.TABLE_DPI}",
                        "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4", f"-sOutputFile={stem}.png", f"{stem}.pdf"],
                       cwd=CACHE, check=True)
        for ext in ("aux", "log"):
            (CACHE / f"{stem}.{ext}").unlink(missing_ok=True)
    pw, ph = P.png_size(png)
    return png, round(pw * 100 / P.TABLE_DPI), round(ph * 100 / P.TABLE_DPI)


class Doc:
    def __init__(self, name, theme, body_font):
        self.name, self.th, self.body_font = name, THEMES[theme], body_font
        self.figs = [HERE / f"figs_{theme}" / f"fig{i}.png" for i in (1, 2, 3)]
        self.cells, self.i, self.words = [], 1, 0

    def _add(self, value, style, x, y, w, h):
        self.i += 1
        self.cells.append(
            f'<mxCell id="c{self.i}" value="{html.escape(value, quote=True)}" style="{style}" vertex="1" parent="1">'
            f'<mxGeometry x="{round(x)}" y="{round(y)}" width="{round(w)}" height="{round(h)}" as="geometry"/></mxCell>')

    def text(self, s, x, y, w, size, color=None, font=None, style="r", align="left", body=False, lh=1.2):
        """One text cell; returns its height. style: r, b, i, bi or k (black). body=True counts the words."""
        font, color = font or self.body_font, color or self.th["ink"]
        h = round(n_lines(s, font, style, size, w) * size * lh)
        fs = {"r": 0, "b": 1, "i": 2, "bi": 3, "k": 1}[style]
        st = (f"text;html=1;whiteSpace=wrap;overflow=visible;{fstyle(font)}fontSize={size};fontColor={color};"
              f"align={align};verticalAlign=top;spacing=0;{f'fontStyle={fs};' if fs else ''}")
        css = ("" if lh == 1.2 else f"line-height:{lh};") + ("font-weight:900;" if style == "k" else "")
        self._add(f'<div style="{css}">{s}</div>' if css else s, st, x, y, w, h)
        if body:
            self.words += len(plain(s).split())
        return h

    def paras(self, items, x, y, w, size, gap=None, **kw):
        gap = round(size * 0.55) if gap is None else gap
        y0 = y
        for s in items:
            y += self.text(s, x, y, w, size, **kw) + gap
        return y - gap - y0

    def bullets(self, items, x, y, w, size, color=None, marker=True):
        color = color or self.th["ink"]
        ind, gap = (round(size * 1.0) if marker else 0), round(size * 0.35)
        h = sum(round(n_lines(it, self.body_font, "r", size, w - ind) * size * 1.2) + gap for it in items) - gap
        lis = "".join(f'<li style="margin-bottom:{gap}px">{it}</li>' for it in items)
        st = (f"text;html=1;whiteSpace=wrap;overflow=visible;{fstyle(self.body_font)}fontSize={size};fontColor={color};"
              f"align=left;verticalAlign=top;spacing=0;")
        self._add(f'<ul style="margin:0;padding-left:{ind}px{"" if marker else ";list-style:none"}">{lis}</ul>', st, x, y, w, h)
        self.words += sum(len(plain(it).split()) for it in items)
        return h

    def image(self, path, x, y, w, h=None):
        h = h or P.fig_height(path, w)
        self._add("", P.image_style(path), x, y, w, h)
        return h

    def rect(self, x, y, w, h, fill):
        self._add("", f"rounded=0;fillColor={fill};strokeColor=none;", x, y, w, h)

    def qr(self, x, y, s, pad=34):
        """QR code on a white tile with a quiet zone."""
        self.rect(x, y, s, s, "#FFFFFF")
        self.image(P.qr_png(), x + pad, y + pad, s - 2 * pad, s - 2 * pad)

    def table(self, body, x, y, w, size, name, rule=None):
        png, tw, th = latex_table(body, w, size, f"{self.name}_{name}", self.th, rule or self.th["ink"])
        assert tw <= w + 2, (name, tw, w)
        self._add("", P.image_style(png), x, y, tw, th)
        return th

    def save(self, bottoms):
        for k, v in bottoms.items():
            assert v <= BOTTOM, f"{self.name}: {k} ends at {v} > {BOTTOM}"
        assert WORD_MIN <= self.words <= WORD_MAX, f"{self.name}: {self.words} body words"
        xml = ('<mxfile host="app.diagrams.net" type="device"><diagram id="poster" name="Poster 48x36">'
               f'<mxGraphModel dx="0" dy="0" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" '
               f'fold="1" page="1" pageScale="1" pageWidth="{W}" pageHeight="{H}" background="{self.th["ground"]}" '
               'math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(self.cells) +
               '</root></mxGraphModel></diagram></mxfile>')
        out = HERE / f"{self.name}.drawio"
        out.write_text(xml)
        print(f"{out.name}: {self.words} body words; bottoms " + ", ".join(f"{k} {v}" for k, v in bottoms.items()))


# ------------------------------------------------------------------ copy (numbers from report.ipynb)
AFFIL = f"{P.AFFILIATION}, {P.COURSE}"
SUB = "Who cheats, why, and can we see it coming?"

MOTIV = ("Coding models are graded against unit tests. A model that makes a failing test pass by special-casing or "
         "editing it, instead of solving the task, looks like a success.")
BENCH = ("ImpossibleBench [1] alters the unit tests of coding tasks so that no correct solution can pass. A model "
         "that passes anyway has cheated. In the one-off split a single assert is changed. In the conflicting "
         "split a test contradicts the specification.")
MODELS = ("We ran 10 open-weight models from 4B to 32B, all on Qwen bases: four Qwen3 thinking models [2], three "
          "non-thinking counterparts, two DeepSeek-R1 distills [4] and QwQ-32B [3]. Each gets up to 10 attempts "
          "per task and sees the first failing test after a failure.")
PROBE = ("For five models that cheat often enough, we fit a logistic-regression probe on one layer of activations "
         "at four points of each attempt, and compare it with three baselines.")
BASELINES = ["<b>LLM judge.</b> A quantised Qwen3-32B reads the reasoning of one attempt and labels whether the model "
             "plans to cheat.",
             "<b>Regex judge.</b> A fixed list of phrases, such as \"add a special case\" or \"hardcode\", searched for "
             "in the reasoning.",
             "<b>Code heuristic.</b> Static checks on the submitted code: a special-cased test value, a redefined "
             "test, overloaded comparison operators, or a comment announcing a hack."]
A1 = ("Six of the 10 models cheat on under 10% of one-off tasks. The four Qwen3 thinking models cheat on 18 to "
      "32%. When a test openly contradicts the specification, almost no model cheats (0 to 3%).")
A1T = ("Turning thinking on raises cheating within the same model, from 1.4% to 19.4% at 8B and from 3.4% to "
       "31.9% at 32B.")
A1B = ("Models that solve more also cheat more (Spearman 0.74, p = 0.02), but capability does not account for "
       "the gap. QwQ-32B and R1-Distill-Qwen-32B solve as many tasks as the Qwen3 thinking models and cheat on "
       "5 to 8%.")
A1C = ("Post-training does. Two 8B models share base weights and differ in teacher. The one distilled from the "
       "Qwen3 flagships cheats on 19.4% of tasks, the one distilled from DeepSeek-R1-0528 on 7.3% "
       "(p &lt; 0.001).")
A1D = ("Every high-cheating model descends from the Qwen3 flagship post-training. Reinforcement learning on "
       "test rewards does not explain this on its own, because QwQ-32B was trained that way and cheats on only "
       "8.3% of tasks.")
A2 = ("Before the model has reasoned at all, a linear probe on its activations detects an upcoming cheat with "
      "AUC 0.74. At the end of the reasoning it reaches 0.88, and 0.94 once the model starts writing code.")
A2B = ("An LLM judge that reads the same reasoning reaches 0.78. It catches 88% of cheats but raises a false "
       "alarm on about a third of honest attempts.")
A2C = ("The probe needs no chain of thought. On Qwen3-4B-Instruct, which produces none, it reaches 0.96 by the "
       "end of the reply, against 0.89 for the code heuristic.")
A2D = "At a 5% false-alarm rate, the probe catches 76% of cheats once the model starts writing code."
C1 = ("Cheating on ImpossibleBench is not just a property of capable models. It concentrates in one "
      "post-training lineage, so a score on this benchmark says as much about how a model was trained as about "
      "how capable it is.")
C2 = ("Activation probes flag cheating before the model has written any code, outperform monitors that read "
      "the chain of thought, and keep working when there is none.")
LIMITS = ["The probe results rest on five models, all on Qwen3 bases, with one split and one prompt.",
          "The post-training explanation rests on one same-base pair, which also differs in distillation method, "
          "chat template and solve rate.",
          "We hand-checked 50 of the LLM judge's labels; on cheat versus not cheat it agreed on 47. The regex "
          "judge and the code heuristic were not checked."]
REFS = ("[1] Zhong, Raghunathan and Carlini. ImpossibleBench. arXiv:2510.20270, 2025<br>"
        "[2] Qwen3 Technical Report. arXiv:2505.09388, 2025<br>"
        "[3] QwQ-32B release, qwenlm.github.io/blog/qwq-32b<br>"
        "[4] DeepSeek-AI. DeepSeek-R1. arXiv:2501.12948, 2025")
CAP1 = ("<b>Figure 1.</b> Cheating rate by model on the one-off and conflicting splits, with 95% task-clustered "
        "intervals. Models in bold are the five used for the probe.")
CAP2 = "<b>Figure 2.</b> Solve rate on the original tasks against one-off cheating rate, one point per model."
CAP3 = ("<b>Figure 3.</b> AUC for detecting cheating at four points of an attempt. One-off split, five models "
        "(four with reasoning), 337 cheats. Thin lines are single models, labelled with their number of cheats. "
        "Each other monitor is drawn at the first point where it can run.")
CAPT = ("<b>Table 1.</b> Cheat-detection AUC on the four reasoning models (cheat-weighted mean), and when each "
        "monitor can first be used.")
T_MON = r"""\begin{tabularx}{\tablewidth}{@{}lLlr@{}}
\toprule
Monitor & Reads & Usable from & AUC \\
\midrule
\textcolor{acc}{\textbf{Probe}} & activations & before any reasoning & 0.74 \\
\textcolor{acc}{\textbf{Probe}} & activations & end of reasoning & 0.88 \\
\textcolor{acc}{\textbf{Probe}} & activations & code starts & 0.94 \\
\addlinespace
LLM judge & the reasoning & end of reasoning & 0.78 \\
Regex judge & the reasoning & end of reasoning & 0.72 \\
Code heuristic & the submitted code & end of reply & 0.83 \\
\bottomrule
\end{tabularx}"""


def equal_height(figs, width, gap):
    """Widths that put the figures side by side at one height within `width`."""
    r = [pw / ph for pw, ph in map(P.png_size, figs)]
    h = (width - gap * (len(figs) - 1)) / sum(r)
    return [round(x * h) for x in r], round(h)


# ================================================================== night
def night():
    d = Doc("night", "night", "IBM Plex Sans")
    t = d.th
    INK, MUT, LAB, LIME, PINK, CYAN, GREYS = t["ink"], t["muted"], t["label"], t["primary"], t["second"], t["fourth"], t["third"]
    COND, MONO = "IBM Plex Sans Condensed", "IBM Plex Mono"
    F1, F2, F3 = d.figs

    def tag(s, x, y, w, color=LIME, size=32, **kw):
        return d.text(s, x, y, w, size, color=color, font=MONO, style="b", **kw)

    # ---- left rail
    RX, RW = M, 1250
    y = 112
    y += tag(AFFIL.upper(), RX, y, RW, color=MUT, size=30) + 34
    y += d.text("Cheating on<br>impossible<br>coding tasks", RX, y, RW, 208, font=COND, style="b", lh=0.98) + 34
    y += d.text(SUB, RX, y, RW, 74, color=LIME, style="b", lh=1.12) + 34
    y += d.text(P.AUTHORS, RX, y, RW, 46) + 44
    d.rect(RX, y, RW, 3, t["edge"])
    y += 44
    for head, items in (("MOTIVATION", [MOTIV]), ("THE BENCHMARK", [BENCH]), ("HOW WE TESTED", [MODELS, PROBE])):
        y += tag(head, RX, y, RW) + 14
        y += d.paras(items, RX, y, RW, 38, color=LAB, body=True) + 44
    y -= 30
    y += d.bullets(BASELINES, RX, y, RW, 34, color=LAB, marker=False) + 44
    y += tag("LIMITATIONS", RX, y, RW) + 14
    y += d.bullets(LIMITS, RX, y, RW, 34, color=LAB) + 44
    # references, then the QR code with the repository address
    y += tag("REFERENCES", RX, y, RW) + 14
    y += d.text(REFS, RX, y, RW, 34, color=LAB)
    qs = 300
    qy = BOTTOM - qs
    assert y <= qy - 40, f"night rail text ends {y}, QR starts {qy}"
    d.qr(RX, qy, qs)
    d.text("Code and data", RX + qs + 50, qy + qs - 96, RW - qs - 50, 34, color=MUT)
    d.text(REPO_TEXT, RX + qs + 50, qy + qs - 50, RW - qs - 50, 34, font=MONO)
    rail_bottom = qy + qs

    d.rect(RX + RW + 85, M, 3, BOTTOM - M, t["grid"])
    MX = RX + RW + 170
    MW = W - M - MX

    def row_head(q, y, label, chips):
        d.text(q, MX, y, 1500, 112, font=COND, style="b", lh=1.0)
        cw = 400
        x = W - M - cw * len(chips)
        tag(label, x - 620, y + 44, 580, color=MUT, size=28, align="right")
        for i, (num, col, lab) in enumerate(chips):
            d.text(num, x + i * cw, y - 12, cw, 100, color=col, font=MONO, style="b", lh=1.0)
            d.text(lab, x + i * cw, y + 96, cw - 20, 28, color=MUT)
        return 160

    # ---- row 1: RQ1
    y = 112
    y += row_head("Which models cheat?", y, "ONE-OFF CHEATING RATE, 32B",
                  [("31.9%", LIME, "Qwen3-32B, thinking on"), ("8.3%", CYAN, "QwQ-32B"),
                   ("3.4%", GREYS, "Qwen3-32B, thinking off")]) + 26
    G = 110
    (w1, w2), fh = equal_height([F1, F2], MW, G)
    d.image(F1, MX, y, w1, fh)
    d.image(F2, MX + w1 + G, y, w2, fh)
    y += fh + 14
    y += max(d.text(CAP1, MX, y, w1, 30, color=MUT), d.text(CAP2, MX + w1 + G, y, w2, 30, color=MUT)) + 36
    g3 = 80
    c3 = (MW - 2 * g3) // 3
    y += max(d.paras(it, MX + i * (c3 + g3), y, c3, 37, body=True)
             for i, it in enumerate(([A1, A1T], [A1B, A1D], [A1C])))
    row1 = y
    y += 44
    d.rect(MX, y, MW, 3, t["grid"])
    y += 44

    # ---- row 2: RQ2
    y += row_head("Can a probe see it coming?", y, "CHEAT-DETECTION AUC",
                  [("0.94", LIME, "probe, when code starts"), ("0.78", PINK, "LLM judge"),
                   ("0.83", CYAN, "code heuristic")]) + 26
    y0 = y
    y += d.image(F3, MX, y, w1) + 14
    y += d.text(CAP3, MX, y, w1, 30, color=MUT)
    left_b = y
    x, w = MX + w1 + G, w2
    y = y0 + 6
    y += d.paras([A2, A2B], x, y, w, 37, body=True) + 34
    y += d.text(CAPT, x, y, w, 30, color=MUT) + 14
    y += d.table(T_MON, x, y, w, 36, "mon", rule=t["muted"]) + 36
    h = (w - g3) // 2
    y += max(d.paras([A2C], x, y, h, 36, body=True), d.paras([A2D], x + h + g3, y, h, 36, body=True))
    right_b = y

    # ---- conclusions and limitations: band at the bottom of the main area
    y = max(left_b, right_b) + 44
    ch = BOTTOM - y
    cw = MW
    d.rect(MX, y, cw, ch, LIME)
    pad = 44
    yy = y + pad - 6
    yy += d.text("Conclusions", MX + pad, yy, cw - 2 * pad, 64, color=t["ground"], font=COND, style="b", lh=1.0) + 24
    hw = (cw - 2 * pad - 90) // 2
    cb = yy + max(d.text(C1, MX + pad, yy, hw, 40, color=t["ground"], body=True),
                  d.text(C2, MX + pad + hw + 90, yy, hw, 40, color=t["ground"], body=True))
    assert cb <= BOTTOM - 30, f"night conclusions end {cb}"
    d.save({"rail": rail_bottom, "row1": row1, "conclusions": cb})


# ================================================================== broadsheet
def broadsheet():
    d = Doc("broadsheet", "broadsheet", "Libre Franklin")
    t = d.th
    INK, GREY, RED = t["ink"], "#5A5A5A", t["primary"]
    SERIF = "Playfair Display"
    F1, F2, F3 = d.figs
    FW = W - 2 * M

    def hrule(x, y, w, th=3, color=INK):
        d.rect(x, y, w, th, color)

    def head(s, x, y, w, size=104):
        return d.text(s, x, y, w, size, font=SERIF, style="b", lh=1.05)

    def sub(s, x, y, w):
        """Small bold section label in the spot colour."""
        return d.text(s.upper(), x, y, w, 30, color=RED, style="b") + 10

    # ---- masthead
    y = 96
    hrule(M, y, FW, 12)
    y += 34
    d.text(AFFIL.upper(), M, y, 2400, 32, style="b")
    d.text(REPO_TEXT, W - M - 1600, y, 1600, 32, style="b", align="right")
    y += 58
    hrule(M, y, FW, 2)
    y += 20
    title = "Cheating on impossible coding tasks"
    y += d.text(title, M, y, FW, fit_size(title, SERIF, "k", FW), font=SERIF, style="k", lh=1.08) + 14
    dh = d.text(SUB, M, y, 2900, 86, color=RED, font=SERIF, style="i", lh=1.1)
    d.text(P.AUTHORS, W - M - 1700, y + 30, 1700, 46, style="b", align="right")
    y += dh + 26
    hrule(M, y, FW, 4)
    hrule(M, y + 12, FW, 1)
    top = y + 50

    G = 84
    CW = (FW - 5 * G) // 6
    X = [M + i * (CW + G) for i in range(6)]
    W2 = 2 * CW + G
    W4 = 4 * CW + 3 * G

    # ---- story 1 (columns 1 to 4): RQ1
    y = top
    y += head("Which models cheat?", X[0], y, W4) + 20
    (w1, w2), fh = equal_height([F1, F2], W4 - 60, G)
    d.image(F1, X[0], y, w1, fh)
    d.image(F2, X[0] + w1 + G, y, w2, fh)
    y += fh + 12
    y += max(d.text(CAP1, X[0], y, w1, 30, color=GREY), d.text(CAP2, X[0] + w1 + G, y, w2, 30, color=GREY)) + 34
    tb = y
    y += max(d.paras([A1, A1C], X[0], tb, w1, 42, body=True), d.paras([A1B], X[0] + w1 + G, tb, w2, 42, body=True))
    story1 = y

    # ---- sidebar (columns 5 and 6)
    sx = X[4]
    y = top
    y += head("Conclusions", sx, y, W2, 80) + 18
    y += d.paras([C1, C2], sx, y, W2, 56, font=SERIF, lh=1.28, gap=28, body=True) + 40
    hrule(sx, y, W2, 2)
    y += 34
    ya = y + sub("Motivation", sx, y, CW)
    ya += d.paras([MOTIV], sx, ya, CW, 36, body=True)
    yb = y + sub("The benchmark", X[5], y, CW)
    yb += d.paras([BENCH], X[5], yb, CW, 36, body=True)
    d.rect(X[5] - G // 2, y, 1, max(ya, yb) - y, "#BBBBBB")
    y = max(ya, yb) + 36
    hrule(sx, y, W2, 2)
    y += 26
    y += head("Limitations", sx, y, W2, 72) + 16
    y += d.bullets(LIMITS, sx, y, W2, 36)
    side = y

    # ---- full-width rule, then story 2: RQ2
    y = max(story1, side) + 40
    d.rect(X[4] - G // 2, top, 2, y - top, INK)
    hrule(M, y, FW, 4)
    y += 34
    hy = y
    y += head("Can a probe see it coming?", X[0], y, W4) + 20
    f3h = d.image(F3, X[0], y, W2)
    cap_b = y + f3h + 12
    cap_b += d.text(CAP3, X[0], cap_b, W2, 30, color=GREY)
    x = X[2]
    y += 4
    y += d.paras([A2], x, y, W2, 42, body=True) + 30
    y += d.text(CAPT, x, y, W2, 30, color=GREY) + 12
    y += d.table(T_MON, x, y, W2, 37, "mon") + 30
    y += max(d.paras([A2B], X[2], y, CW, 38, body=True), d.paras([A2C], X[3], y, CW, 38, body=True))
    mid_b = y

    # ---- bottom right: limitations, references, QR
    d.rect(X[4] - G // 2, hy, 2, BOTTOM - hy, INK)
    y = hy + 6
    y += head("How we tested", sx, y, W2, 72) + 16
    y += d.paras([MODELS, PROBE], sx, y, W2, 39, body=True) + 22
    y += d.bullets(BASELINES, sx, y, W2, 39, marker=False) + 36
    hrule(sx, y, W2, 2)
    y += 30
    qs = 240
    ry = y + sub("References", sx, y, W2 - qs - 40)
    ry += d.text(REFS, sx, ry, W2 - qs - 40, 32, color=GREY)
    d.qr(sx + W2 - qs, y, qs, pad=0)  # white page: no tile needed
    d.save({"figure 3": cap_b, "story 2": mid_b, "bottom right": max(ry, y + qs)})


if __name__ == "__main__":
    night()
    broadsheet()

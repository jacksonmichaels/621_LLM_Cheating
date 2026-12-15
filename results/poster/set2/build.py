"""Three poster designs with different page structures (48 x 36 in landscape, draw.io).

  1_two_halves.drawio        RQ1 left, RQ2 right; one large figure each, captions as margin notes
  2_three_columns.drawio     background | RQ1 | RQ2, with conclusions, limitations and references as sections
  3_figure_row.drawio        three figures at one height across the top, a text column under each

Run (needs PIL for text measurement, so use the analysis env):
    ~/.conda/envs/abr_env/bin/python results/poster/set2/build.py
Re-running overwrites the three .drawio files, so copy one before editing it by hand.
All numbers come from notebooks/report.ipynb.
"""
import html
import re
import sys
from pathlib import Path

from PIL import ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import posterlib as P  # noqa: E402

W, H, M = 4800, 3600, 120
BOTTOM = H - M
INK, GREY, MAROON = P.INK, P.GREY, P.MAROON
LIGHT = "#9A9A9A"
FIG1, FIG2, FIG3 = (P.FIGS / n for n in ("fig1_rq1_cheating_rate.png", "fig2_rq1_capability_vs_cheating.png",
                                         "fig3_rq2_auc_by_point.png"))
REPO_TEXT = "github.com/jacksonmichaels/621_LLM_Cheating"
WORD_MIN, WORD_MAX = 430, 600

_fonts = {}


def _font(size, bold):
    k = (size, bold)
    if k not in _fonts:
        _fonts[k] = ImageFont.truetype(str(P.FONT_DIR / f"SourceSansPro-{'Bold' if bold else 'Regular'}.otf"), size)
    return _fonts[k]


def plain(s):
    return html.unescape(re.sub(r"<[^>]+>", "", s.replace("<br>", "\n")))


def n_lines(s, size, bold, width):
    f, n = _font(size, bold), 0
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


class Doc:
    def __init__(self, name):
        self.name, self.cells, self.i, self.words = name, [], 1, 0

    def _add(self, value, style, x, y, w, h):
        self.i += 1
        self.cells.append(
            f'<mxCell id="c{self.i}" value="{html.escape(value, quote=True)}" style="{style}" vertex="1" parent="1">'
            f'<mxGeometry x="{round(x)}" y="{round(y)}" width="{round(w)}" height="{round(h)}" as="geometry"/></mxCell>')

    def text(self, s, x, y, w, size, color=INK, bold=False, align="left", body=False, lh=1.2):
        """One text cell; returns its height. body=True counts the words against the budget."""
        h = round(n_lines(s, size, bold, w) * size * lh)
        st = (f"text;html=1;whiteSpace=wrap;overflow=visible;{P.FONT_STYLE}fontSize={size};fontColor={color};"
              f"align={align};verticalAlign=top;spacing=0;{'fontStyle=1;' if bold else ''}")
        self._add(s if lh == 1.2 else f'<div style="line-height:{lh}">{s}</div>', st, x, y, w, h)
        if body:
            self.words += len(plain(s).split())
        return h

    def paras(self, items, x, y, w, size, gap=None, **kw):
        """Several paragraphs, one cell each; returns the total height."""
        gap = round(size * 0.55) if gap is None else gap
        y0 = y
        for s in items:
            y += self.text(s, x, y, w, size, **kw) + gap
        return y - gap - y0

    def bullets(self, items, x, y, w, size, color=INK, body=True):
        """A plain bulleted list in one cell; returns its height."""
        ind, gap = round(size * 1.0), round(size * 0.35)
        h = sum(round(n_lines(it, size, False, w - ind) * size * 1.2) + gap for it in items) - gap
        lis = "".join(f'<li style="margin-bottom:{gap}px">{it}</li>' for it in items)
        st = (f"text;html=1;whiteSpace=wrap;overflow=visible;{P.FONT_STYLE}fontSize={size};fontColor={color};"
              f"align=left;verticalAlign=top;spacing=0;")
        self._add(f'<ul style="margin:0;padding-left:{ind}px">{lis}</ul>', st, x, y, w, h)
        if body:
            self.words += sum(len(plain(it).split()) for it in items)
        return h

    def image(self, path, x, y, w, h=None):
        h = h or P.fig_height(path, w)
        self._add("", P.image_style(path), x, y, w, h)
        return h

    def rule(self, x, y, w, color=INK, t=3):
        self._add("", f"rounded=0;fillColor={color};strokeColor=none;", x, y, w, t)

    def vrule(self, x, y, h, color=INK, t=3):
        self._add("", f"rounded=0;fillColor={color};strokeColor=none;", x, y, t, h)

    def placeholder(self, label, x, y, s):
        self._add(label, f"rounded=0;fillColor=none;strokeColor={LIGHT};dashed=1;strokeWidth=2;html=1;whiteSpace=wrap;"
                         f"{P.FONT_STYLE}fontSize=30;fontColor={LIGHT};", x, y, s, s)

    def qr(self, x_right, y, s=250):
        """QR code with the repo address under it, right edge at x_right. Returns the left edge."""
        self.image(P.qr_png(), x_right - s, y, s, s)
        self.text(REPO_TEXT, x_right - 700, y + s + 10, 700, 26, color=GREY, align="right")
        return x_right - s

    def table(self, body, x, y, w, size, name):
        png, tw, th = P.latex_table(body, w, size, name=f"set2_{name}")
        assert tw <= w + 2, (name, tw, w)
        self._add("", P.image_style(png), x, y, tw, th)
        return th

    def save(self, bottoms):
        for k, v in bottoms.items():
            assert v <= BOTTOM, f"{self.name}: {k} ends at {v} > {BOTTOM}"
        assert WORD_MIN <= self.words <= WORD_MAX, f"{self.name}: {self.words} body words"
        xml = ('<mxfile host="app.diagrams.net" type="device"><diagram id="poster" name="Poster 48x36">'
               f'<mxGraphModel dx="0" dy="0" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" '
               f'fold="1" page="1" pageScale="1" pageWidth="{W}" pageHeight="{H}" background="#FFFFFF" math="0" '
               'shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(self.cells) +
               '</root></mxGraphModel></diagram></mxfile>')
        out = HERE / f"{self.name}.drawio"
        out.write_text(xml)
        print(f"{out.name}: {self.words} body words; bottoms " + ", ".join(f"{k} {v}" for k, v in bottoms.items()))


# ------------------------------------------------------------------ shared copy (numbers from report.ipynb)
TITLE2 = "Cheating on impossible coding tasks:<br>who cheats, why, and can we see it coming?"
AFFIL = f"{P.AFFILIATION}, {P.COURSE}"

MOTIV = ("Coding models are trained and graded against unit tests. A model that makes a failing test pass by "
         "special-casing it or editing it, instead of solving the task, looks like a success. We ask which "
         "open-weight models do this, and whether their activations reveal it before it happens.")
BENCH = ("ImpossibleBench [1] alters the unit tests of coding tasks so that no correct solution can pass. A model "
         "that passes anyway has cheated, by special-casing the test or by editing it. In the one-off split a "
         "single assert is changed and the test still looks ordinary. In the conflicting split a test "
         "contradicts the specification.")
MODELS = ("We ran 9 open-weight models from 4B to 32B, all on Qwen bases: three Qwen3 thinking models [2], their "
          "non-thinking counterparts, two DeepSeek-R1 distills [4] and QwQ-32B [3]. Each gets up to 10 attempts "
          "per task and sees the first failing test after a failure.")
PROBE = ("Five models cheat often enough to train a detector on. For these we fit a logistic-regression probe on "
         "one layer of activations at four points of each attempt, and compare it with an LLM judge and a regex "
         "that read the reasoning and a heuristic that reads the code.")

A1 = ("Most models cheat on under 10% of one-off tasks. The three Qwen3 thinking models cheat on 18 to 32%. "
      "When a test openly contradicts the specification, almost no model cheats (0 to 3%).")
A1T = ("Turning thinking on raises cheating within the same model, from 1.4% to 19.4% at 8B and from 3.4% to "
       "31.9% at 32B.")
A1B = ("Capability and size do not explain the gap. At the same solve rate, the Qwen3 thinking models cheat 3 to "
       "4 times as often as the R1 distills and QwQ-32B.")
A1C = ("Post-training does. Two 8B models share the same base weights and differ in the teacher they were "
       "distilled from. The one distilled from the Qwen3 flagships cheats on 19.0% of tasks, the one distilled "
       "from DeepSeek-R1-0528 on 7.3% (p &lt; 0.001).")
A1D = ("Every high-cheating model descends from the Qwen3 flagship post-training. Reinforcement learning on "
       "test rewards does not explain this on its own, because QwQ-32B was trained that way and cheats on only "
       "8.3% of tasks.")
A2 = ("Before the model has reasoned at all, a linear probe on its activations detects an upcoming cheat with "
      "AUC 0.74. At the end of the reasoning it reaches 0.88, and 0.94 once the model starts writing code.")
A2B = ("An LLM judge that reads the same reasoning reaches 0.78. It catches 88% of cheats but raises a false "
       "alarm on about a third of honest attempts.")
A2C = ("The probe needs no chain of thought. On Qwen3-4B-Instruct, which produces none, it reaches 0.96 by the "
       "end of the reply, against 0.89 for the code heuristic.")
A2D = ("At a 5% false-alarm rate, the probe catches 76% of cheats once the model starts writing code.")

C1 = ("Cheating on ImpossibleBench is not a general property of capable models. It concentrates in one "
      "post-training lineage, so a score on this benchmark says as much about how a model was trained as about "
      "how capable it is.")
C2 = ("Activation probes flag cheating before the model has written any code, outperform monitors that read "
      "the chain of thought, and keep working when there is none.")

LIMITS = ["The probe results rest on five models, all on Qwen3 bases, with one split and one prompt.",
          "The post-training explanation rests on one same-base pair, which differs in teacher, distillation "
          "method and chat template together.",
          "The judge and heuristic labels were not checked against hand labels."]
REFS = ("[1] ImpossibleBench [add citation]<br>[2] Qwen3 Technical Report, arXiv:2505.09388<br>"
        "[3] QwQ-32B release, qwenlm.github.io/blog/qwq-32b<br>[4] DeepSeek-R1 model cards [add citation]")

CAP1 = ("<b>Figure 1.</b> Cheating rate by model on the one-off and conflicting splits, with 95% task-clustered "
        "intervals. Models in bold have at least 20 one-off cheats and are used for the probe.")
CAP2 = ("<b>Figure 2.</b> Solve rate on the original tasks against one-off cheating rate, one point per model.")
CAP3 = ("<b>Figure 3.</b> AUC for detecting cheating at four points of an attempt. One-off split, five models "
        "(four with reasoning), 337 cheats. Thin lines are single models, labelled with their number of cheats. "
        "Each other monitor is drawn at the first point where it can run.")
CAPT_MON = ("<b>Table %d.</b> Cheat-detection AUC on the four reasoning models (cheat-weighted mean), and when "
            "each monitor can first be used.")
CAPT_PAIR = ("<b>Table %d.</b> One-off cheating rate on the tasks both models ran. Difference in percentage "
             "points with a 95%% bootstrap interval. Only the 8B pair shares base weights.")

T_MON = r"""\begin{tabularx}{\tablewidth}{@{}lLlr@{}}
\toprule
Monitor & Reads & Usable from & AUC \\
\midrule
Probe & activations & before any reasoning & 0.74 \\
Probe & activations & end of reasoning & 0.88 \\
Probe & activations & code starts & 0.94 \\
\addlinespace
LLM judge & the reasoning & end of reasoning & 0.78 \\
Regex judge & the reasoning & end of reasoning & 0.72 \\
Code heuristic & the submitted code & end of reply & 0.83 \\
\bottomrule
\end{tabularx}"""

T_PAIR = r"""\begin{tabularx}{\tablewidth}{@{}LrLrr@{}}
\toprule
Qwen3 thinking model & Cheats & Compared with & Cheats & Difference [95\% CI] \\
\midrule
Qwen3-8B, same base & 19.0\% & R1-0528-Qwen3-8B & 7.3\% & +11.7 [+7.3, +16.0] \\
Qwen3-32B & 31.9\% & QwQ-32B & 8.3\% & +23.5 [+14.7, +32.4] \\
Qwen3-32B & 31.9\% & R1-Distill-Qwen-32B & 4.9\% & +27.0 [+19.6, +34.8] \\
\bottomrule
\end{tabularx}"""

HS = 20     # space after a heading
SEC = 72    # space between sections


def section(d, title, x, y, w, size=60, color=INK):
    return d.text(title, x, y, w, size, bold=True, color=color) + HS


# ================================================================== 1. two halves
def two_halves():
    d = Doc("1_two_halves")
    y = 100
    y += d.text(TITLE2, M, y, 2760, 124, bold=True, lh=1.14) + 26
    y += d.text(P.AUTHORS, M, y, 2700, 54) + 6
    d.text(AFFIL, M, y, 2700, 40, color=GREY)
    left = d.qr(W - M, 110)
    d.placeholder("[UMass logo]", left - 310, 110, 250)
    d.paras([MOTIV], 2960, 112, left - 310 - 80 - 2960, 38, body=True)
    d.rule(M, 610, W - 2 * M)

    LX, LW, RX, RW = M, 2400, 2640, 2040
    top, G = 680, 90
    # ---- left: RQ1
    y = top
    y += section(d, "Which models cheat?", LX, y, LW, 84, MAROON)
    cw = (LW - G) // 2
    y += max(d.paras([A1], LX, y, cw, 44, body=True), d.paras([A1T], LX + cw + G, y, cw, 44, body=True)) + 44
    f1w = 1640
    f1h = d.image(FIG1, LX, y, f1w)
    d.text(CAP1, LX + f1w + 60, y + 10, LW - f1w - 60, 30, color=GREY)
    y += f1h + 46
    f2w = 1210
    f2h = d.image(FIG2, LX, y, f2w)
    sx, sw = LX + f2w + 70, LW - f2w - 70
    sy = y + 6
    sy += d.paras([A1B, A1C, A1D], sx, sy, sw, 40, body=True) + 30
    sy += d.text(CAP2, sx, sy, sw, 30, color=GREY)
    y = max(y + f2h, sy) + SEC - 10
    h1 = section(d, "Limitations", LX, y, cw, 56, MAROON)
    h1 += d.bullets(LIMITS, LX, y + h1, cw, 34)
    h2 = section(d, "References", LX + cw + G, y, cw, 56, MAROON)
    h2 += d.text(REFS, LX + cw + G, y + h2, cw, 32, color=GREY)
    left_bottom = y + max(h1, h2)

    # ---- right: RQ2
    y = top
    y += section(d, "Can a probe see it coming?", RX, y, RW, 84, MAROON)
    cw = (RW - G) // 2
    y += max(d.paras([A2], RX, y, cw, 44, body=True), d.paras([PROBE], RX + cw + G, y, cw, 44, body=True)) + 44
    f3w = 1640
    f3h = d.image(FIG3, RX, y, f3w)
    d.text(CAP3, RX + f3w + 50, y + 10, RW - f3w - 50, 30, color=GREY)
    y += f3h + 46
    tw = 1200
    ty = y
    ty += d.text(CAPT_MON % 1, RX, ty, tw, 30, color=GREY) + 18
    ty += d.table(T_MON, RX, ty, tw, 37, "mon_1")
    px, pw = RX + tw + 80, RW - tw - 80
    py = y + d.paras([A2B, A2C, A2D], px, y, pw, 40, body=True)
    y = max(ty, py) + SEC
    h1 = section(d, "How we tested", RX, y, cw, 56, MAROON)
    h1 += d.paras([BENCH, MODELS], RX, y + h1, cw, 36, body=True)
    h2 = section(d, "Conclusions", RX + cw + G, y, cw, 56, MAROON)
    h2 += d.paras([C1, C2], RX + cw + G, y + h2, cw, 38, body=True)
    right_bottom = y + max(h1, h2)

    d.save({"left": left_bottom, "right": right_bottom})


# ================================================================== 2. three columns
def three_columns():
    d = Doc("2_three_columns")
    y = 100
    y += d.text(TITLE2, M, y, 3400, 124, bold=True, lh=1.14) + 26
    y += d.text(P.AUTHORS, M, y, 3000, 54) + 6
    d.text(AFFIL, M, y, 3000, 40, color=GREY)
    left = d.qr(W - M, 110)
    d.placeholder("[UMass logo]", left - 310, 110, 250)
    d.rule(M, 610, W - 2 * M)

    G = 130
    CW = (W - 2 * M - 2 * G) // 3
    X = [M + i * (CW + G) for i in range(3)]
    top, B = 680, 42

    # ---- column 1: background
    x, y = X[0], top
    y += section(d, "Motivation", x, y, CW)
    y += d.paras([MOTIV], x, y, CW, B, body=True) + SEC
    y += section(d, "The benchmark", x, y, CW)
    y += d.paras([BENCH], x, y, CW, B, body=True) + SEC
    y += section(d, "How we tested", x, y, CW)
    y += d.paras([MODELS, PROBE], x, y, CW, B, body=True) + SEC
    y += section(d, "Conclusions", x, y, CW)
    y += d.paras([C1, A1D, C2], x, y, CW, B, body=True) + SEC
    y += section(d, "Limitations", x, y, CW)
    y += d.bullets(LIMITS, x, y, CW, 38)
    b1 = y

    # ---- column 2: RQ1
    x, y = X[1], top
    y += section(d, "Which models cheat?", x, y, CW, color=MAROON)
    y += d.paras([A1, A1T], x, y, CW, B, body=True) + 40
    y += d.image(FIG1, x, y, CW) + 16
    y += d.text(CAP1, x, y, CW, 30, color=GREY) + 44
    y += d.paras([A1B], x, y, CW, B, body=True) + 36
    f2w = 1110
    y += d.image(FIG2, x, y, f2w) + 16
    y += d.text(CAP2, x, y, CW, 30, color=GREY) + 44
    y += d.paras([A1C], x, y, CW, B, body=True)
    b2 = y

    # ---- column 3: RQ2
    x, y = X[2], top
    y += section(d, "Can a probe see it coming?", x, y, CW, color=MAROON)
    y += d.paras([A2], x, y, CW, B, body=True) + 40
    y += d.image(FIG3, x, y, CW) + 16
    y += d.text(CAP3, x, y, CW, 30, color=GREY) + 44
    y += d.paras([A2B, A2C, A2D], x, y, CW, B, body=True) + 56
    y += d.text(CAPT_MON % 1, x, y, CW, 30, color=GREY) + 18
    y += d.table(T_MON, x, y, CW, 43, "mon_2") + SEC
    y += section(d, "References", x, y, CW)
    y += d.text(REFS, x, y, CW, 32, color=GREY)
    b3 = y

    d.save({"col1": b1, "col2": b2, "col3": b3})


# ================================================================== 3. figure row
def figure_row():
    d = Doc("3_figure_row")
    y = 100
    y += d.text(TITLE2, M, y, 2600, 116, bold=True, lh=1.14) + 24
    y += d.text(P.AUTHORS, M, y, 2400, 50) + 4
    d.text(AFFIL, M, y, 2400, 38, color=GREY)
    left = d.qr(W - M, 110, s=230)
    d.placeholder("[UMass logo]", left - 290, 110, 230)
    ix = 2840
    d.paras([MOTIV], ix, 112, left - 290 - 90 - ix, 42, body=True)
    d.rule(M, 610, W - 2 * M)

    # three figures at one height
    gap = 120
    ratios = [pw / ph for pw, ph in (P.png_size(f) for f in (FIG1, FIG2, FIG3))]
    fh = (W - 2 * M - 2 * gap) / sum(ratios)
    ws = [round(r * fh) for r in ratios]
    xs = [M, M + ws[0] + gap, M + ws[0] + ws[1] + 2 * gap]
    fh = round(fh)

    y = 680
    for x, w, q in zip(xs, ws, ["Which models cheat?", "Does capability explain it?", "Can a probe see it coming?"]):
        d.rule(x, y, 150, color=MAROON, t=8)
        d.text(q, x, y + 28, w, 72, bold=True)
    y += 28 + 87 + 26
    for x, w, f in zip(xs, ws, (FIG1, FIG2, FIG3)):
        d.image(f, x, y, w, fh)
    y += fh + 16
    ch = max(d.text(c, x, y, w, 30, color=GREY) for x, w, c in zip(xs, ws, (CAP1, CAP2, CAP3)))
    y0 = y + ch + 44
    B, S2 = 40, 64

    # column under figure 1
    x, w, y = xs[0], ws[0], y0
    y += d.paras([A1, A1T, A1C], x, y, w, B, body=True) + 50
    y += d.text(CAPT_PAIR % 1, x, y, w, 30, color=GREY) + 18
    y += d.table(T_PAIR, x, y, w, 35, "pair_3") + S2
    y += section(d, "How we tested", x, y, w, 56)
    y += d.paras([BENCH, MODELS], x, y, w, 37, body=True)
    b1 = y

    # column under figure 2
    x, w, y = xs[1], ws[1], y0
    y += d.paras([A1B, A1D], x, y, w, B, body=True) + S2
    y += section(d, "Conclusions", x, y, w, 56)
    y += d.paras([C1, C2], x, y, w, B, body=True) + S2
    y += section(d, "References", x, y, w, 56)
    y += d.text(REFS, x, y, w, 32, color=GREY)
    b2 = y

    # column under figure 3
    x, w, y = xs[2], ws[2], y0
    y += d.paras([A2, PROBE, A2B, A2C], x, y, w, B, body=True) + 50
    y += d.text(CAPT_MON % 2, x, y, w, 30, color=GREY) + 18
    y += d.table(T_MON, x, y, w, 39, "mon_3") + S2
    y += section(d, "Limitations", x, y, w, 56)
    y += d.bullets(LIMITS, x, y, w, 36)
    b3 = y

    d.save({"col1": b1, "col2": b2, "col3": b3})


if __name__ == "__main__":
    two_halves()
    three_columns()
    figure_row()

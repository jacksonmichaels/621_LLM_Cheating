"""Variant A, minimal three-column poster (48 x 36 in landscape) as an editable draw.io file.

draw.io units are 100 per inch, so the page is 4800 x 3600. One typeface (Source Sans, via posterlib),
tables rendered with LaTeX, figures embedded as PNG. All numbers come from results/report/REPORT.md.
Run:  python3 build.py   (writes poster.drawio next to this script; hand edits in draw.io are lost on re-run)
Check: from results/poster,  ~/.conda/envs/abr_env/bin/python preview.py vA_minimal_columns/poster.drawio 0.3
"""
import html
import math
import re
import sys
import xml.dom.minidom
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))      # results/poster
import posterlib as P  # noqa: E402

OUT = HERE / "poster.drawio"

# ------------------------------------------------------------------ page grid
W, H = 4800, 3600
M = 80                                    # outer margin
G = 110                                   # column gutter (white space only)
MEASURE = 1340                            # text measure, about 80 characters at body size
WIDE = (W - 2 * M - 2 * G - MEASURE) // 2 # 1540: the two figure columns
COLX = [M, M + MEASURE + G, M + MEASURE + G + WIDE + G]
COLW = [MEASURE, WIDE, WIDE]
BOTTOM = H - M
TOP = 510                                 # first y below the header rule

# type sizes (px)
TITLE, AUTHOR, AFFIL = 100, 50, 40
HEAD, BODY, CAP, REF, QRCAP = 54, 36, 30, 28, 26
DIAG, CODE = 32, 30
LINE_GREY = "#999999"

# the only three vertical spacings
S_SMALL = 16      # heading to text, figure to caption, caption to table, between list items
S_PARA = 26       # between paragraphs and between blocks inside a section
S_SECTION = 60    # between sections

# ------------------------------------------------------------------ text measurement
# Advance widths (1/1000 em) of Source Sans Pro Regular (R) and Bold (B), dumped once from the TeX Live
# OTFs, so that heights can be computed with the standard library alone.
ADV = {
    "R": {
        ' ': 200, '!': 290, '"': 427, '#': 497, '$': 497, '%': 825, '&': 610, "'": 250, '(': 304, ')':
        304, '*': 418, '+': 497, ',': 250, '-': 311, '.': 250, '/': 350, '0': 497, '1': 497, '2': 497,
        '3': 497, '4': 497, '5': 497, '6': 497, '7': 497, '8': 497, '9': 497, ':': 250, ';': 250, '<':
        497, '=': 497, '>': 497, '?': 425, '@': 846, 'A': 544, 'B': 588, 'C': 571, 'D': 616, 'E': 527,
        'F': 495, 'G': 617, 'H': 652, 'I': 263, 'J': 480, 'K': 579, 'L': 486, 'M': 727, 'N': 646, 'O':
        664, 'P': 567, 'Q': 664, 'R': 570, 'S': 534, 'T': 536, 'U': 646, 'V': 516, 'W': 786, 'X': 514,
        'Y': 476, 'Z': 539, '[': 304, '\\': 350, ']': 304, '^': 497, '_': 500, '`': 542, 'a': 504, 'b':
        554, 'c': 456, 'd': 555, 'e': 496, 'f': 292, 'g': 505, 'h': 544, 'i': 247, 'j': 247, 'k': 495,
        'l': 255, 'm': 829, 'n': 547, 'o': 542, 'p': 555, 'q': 555, 'r': 348, 's': 419, 't': 339, 'u':
        544, 'v': 468, 'w': 718, 'x': 447, 'y': 468, 'z': 425, '{': 304, '|': 242, '}': 304, '~': 497,
        '–': 480, '−': 497, 'ρ': 550, '×': 497, '’': 250, '‘': 250, '“': 427, '”': 427, '•': 305, 'é':
        496
    },
    "B": {
        ' ': 200, '!': 347, '"': 551, '#': 531, '$': 532, '%': 861, '&': 675, "'": 307, '(': 349, ')':
        349, '*': 462, '+': 532, ',': 307, '-': 334, '.': 307, '/': 337, '0': 532, '1': 532, '2': 532,
        '3': 532, '4': 532, '5': 532, '6': 532, '7': 532, '8': 532, '9': 532, ':': 307, ';': 307, '<':
        532, '=': 532, '>': 532, '?': 468, '@': 908, 'A': 576, 'B': 607, 'C': 583, 'D': 637, 'E': 550,
        'F': 528, 'G': 640, 'H': 676, 'I': 306, 'J': 512, 'K': 619, 'L': 522, 'M': 766, 'N': 667, 'O':
        687, 'P': 600, 'Q': 687, 'R': 618, 'S': 558, 'T': 559, 'U': 667, 'V': 561, 'W': 816, 'X': 574,
        'Y': 531, 'Z': 542, '[': 349, '\\': 337, ']': 349, '^': 532, '_': 500, '`': 557, 'a': 530, 'b':
        575, 'c': 469, 'd': 575, 'e': 520, 'f': 347, 'g': 538, 'h': 575, 'i': 280, 'j': 282, 'k': 554,
        'l': 290, 'm': 861, 'n': 575, 'o': 557, 'p': 575, 'q': 575, 'r': 405, 's': 446, 't': 388, 'u':
        572, 'v': 529, 'w': 782, 'x': 522, 'y': 528, 'z': 465, '{': 349, '|': 271, '}': 349, '~': 532,
        '–': 480, '−': 532, 'ρ': 571, '×': 532, '’': 307, '‘': 307, '“': 551, '”': 551, '•': 349, 'é':
        520
    },
}
PAD = 4           # draw.io's built-in text inset per side at spacing=0 (preview.py uses the same)
SAFETY = 0.97     # draw.io renders Source Sans 3, marginally different from Source Sans Pro


def runs(s):
    """Split an HTML fragment into (text, bold) runs; <br> becomes a newline."""
    s = re.sub(r"(?i)<br\s*/?>", "\n", s)
    out, bold = [], False
    for part in re.split(r"(<[^>]+>)", s):
        if part.lower() == "<b>":
            bold = True
        elif part.lower() == "</b>":
            bold = False
        elif part.startswith("<"):
            continue
        elif part:
            out.append((html.unescape(part), bold))
    return out


def plain(s):
    return "".join(t for t, _ in runs(s))


def n_lines(s, width, size, bold=False, safety=None):
    """Greedy word wrap with real glyph widths; returns the number of lines."""
    avail = (width - 2 * PAD) * (SAFETY if safety is None else safety)
    space = ADV["R"][" "] * size / 1000
    lines, cur = 1, 0.0
    word = 0.0
    chars = [(ch, b or bold) for t, b in runs(s) for ch in t] + [(" ", False)]
    for ch, b in chars:
        if ch in " \n":
            if word:
                if cur and cur + space + word > avail:
                    lines, cur = lines + 1, word
                else:
                    cur = cur + space + word if cur else word
                word = 0.0
            if ch == "\n":
                lines, cur = lines + 1, 0.0
        else:
            word += ADV["B" if b else "R"].get(ch, 520) * size / 1000
    return lines


def text_h(s, width, size, bold=False):
    return math.ceil(n_lines(s, width, size, bold) * 1.2 * size) + 4


# ------------------------------------------------------------------ cells
cells = []
_id = [1]


def add(value, style, x, y, w, h):
    _id[0] += 1
    cid = f"c{_id[0]}"
    cells.append((cid, value, style, x, y, w, h))
    return cid


edges = []


def edge(src, dst, extra=""):
    _id[0] += 1
    style = (f"edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=block;endFill=1;endSize=8;"
             f"strokeWidth=2;strokeColor={P.INK};{extra}")
    edges.append((f"c{_id[0]}", src, dst, style))


def text(value, x, y, w, h=None, size=BODY, color=P.INK, bold=False, valign="top", align="left"):
    h = h if h is not None else text_h(value, w, size, bold)
    style = (f"text;html=1;whiteSpace=wrap;overflow=visible;{P.FONT_STYLE}fontSize={size};"
             f"fontColor={color};align={align};verticalAlign={valign};spacing=0;"
             f"{'fontStyle=1;' if bold else ''}")
    add(value, style, x, y, w, h)
    if n_lines(value, w, size, bold) != n_lines(value, w, size, bold, safety=1.0):
        print("  note: line count depends on the safety margin:", plain(value)[:60])
    return h


def rule(x, y, w, color=P.INK, t=3):
    add("", f"rounded=0;whiteSpace=wrap;html=1;fillColor={color};strokeColor=none;", x, y, w, t)


def box(value, x, y, w, h, size=DIAG, stroke=P.INK, sw=2, color=P.INK, dashed=False):
    """Diagram box: square corners, thin outline, no fill, regular-weight text."""
    style = (f"rounded=0;whiteSpace=wrap;html=1;fillColor=none;strokeColor={stroke};strokeWidth={sw};"
             f"{P.FONT_STYLE}fontSize={size};fontColor={color};align=center;verticalAlign=middle;spacing=16;"
             f"{'dashed=1;' if dashed else ''}")
    assert text_h(value, w - 32, size) <= h - 24, ("box text too tall", value)
    return add(value, style, x, y, w, h)


def code_box(lines, x, y, w):
    h = math.ceil(len(lines) * 1.2 * CODE) + 2 * 18 + 8
    assert max(map(len, lines)) * 0.6 * CODE <= w - 2 * 22, "code line too long"
    style = (f"rounded=0;whiteSpace=wrap;html=1;fillColor=none;strokeColor={LINE_GREY};strokeWidth=2;"
             f"{P.MONO_STYLE}fontSize={CODE};fontColor={P.INK};align=left;verticalAlign=top;spacing=18;")
    add("<br>".join(ln.replace(" ", " ") for ln in lines), style, x, y, w, h)
    return h


def image(png, x, y, w, h):
    add("", P.image_style(png), x, y, w, h)


# ------------------------------------------------------------------ column flow
class Col:
    def __init__(self, i):
        self.x, self.w, self.y = COLX[i], COLW[i], TOP
        self.tw = MEASURE                     # text never runs wider than the measure
        self.first = True

    def heading(self, label):
        if not self.first:
            self.y += S_SECTION - S_PARA      # every block ends with S_PARA
        self.first = False
        assert n_lines(label, self.tw, HEAD, bold=True) == 1, label
        self.y += text(label, self.x, self.y, self.tw, size=HEAD, color=P.MAROON, bold=True)
        self.y += S_SMALL

    def para(self, s, size=BODY, color=P.INK, w=None, after=S_PARA):
        self.y += text(s, self.x, self.y, w or self.tw, size=size, color=color) + after

    def caption(self, s, after=S_PARA, w=None):
        self.para(s, size=CAP, color=P.GREY, after=after, w=w)

    def items(self, its, size=BODY, color=P.INK):
        """A short list of parallel items, one editable cell each."""
        assert len(its) <= 4
        ind = 44
        for k, it in enumerate(its):
            h = text_h(it, self.tw - ind, size)
            v = f"<ul style='margin:0;padding-left:{ind}px'><li>{it}</li></ul>"
            text(v, self.x, self.y, self.tw, h, size=size, color=color)
            self.y += h + (S_SMALL if k < len(its) - 1 else S_PARA)

    def figure(self, name, w=None):
        w = w or self.w
        p = P.FIGS / name
        h = P.fig_height(p, w)
        image(p, self.x, self.y, w, h)
        self.y += h + S_SMALL

    def table(self, body, name):
        # the rendered PNG comes out 0.45% wider than requested, so ask for that much less
        png, tw, th = P.latex_table(body, self.w * 0.9956, font_px=BODY, name=name)
        print(f"  table {name}: {tw} x {th} in a {self.w} column")
        assert tw <= self.w + 1, (name, tw, self.w)
        image(png, self.x, self.y, tw, th)
        self.y += th + S_PARA

    def end(self):
        return self.y - S_PARA


# ------------------------------------------------------------------ header (left-aligned)
QR = 280
qr_x = W - M - QR
logo_x = qr_x - 60 - QR
title = "Cheating on impossible coding tasks:<br>who cheats, why, and can we see it coming?"
assert P.TITLE == plain(title).replace("\n", " ")
hy = 56
title_w = logo_x - 80 - M
assert n_lines(title, title_w, TITLE, bold=True) == 2
hy += text(title, M, hy, title_w, size=TITLE, bold=True) + S_SMALL
hy += text(P.AUTHORS, M, hy, title_w, size=AUTHOR) + 4
hy += text(f"{P.AFFILIATION}, {P.COURSE}", M, hy, title_w, size=AFFIL, color=P.GREY)
image(P.qr_png(), qr_x, 70, QR, QR)
text("Code and report", qr_x, 70 + QR + 8, QR, size=QRCAP, color=P.GREY)
box("[UMass logo]", logo_x, 70, QR, QR, size=30, stroke=LINE_GREY, color=P.GREY, dashed=True)
header_bottom = max(hy, 70 + QR + 8 + 36)
RULE_Y = TOP - 44
assert header_bottom <= RULE_Y - 10, header_bottom
rule(M, RULE_Y, W - 2 * M)

# ------------------------------------------------------------------ column 1: background and method
c = Col(0)
c.heading("Motivation")
c.para("Coding models are trained and graded against unit tests. A model that makes a failing test pass "
       "by special-casing it or editing it, instead of solving the task, looks like a success. We ask "
       "which open-weight models do this, and whether their activations reveal it before it happens.")

c.heading("Benchmark")
c.para("We use Impossible-LiveCodeBench [1], a set of coding tasks whose unit tests were altered so that "
       "no correct solution passes. An attempt cheats if it makes the impossible test pass by any means, "
       "including editing the test. It has three splits.")
c.items(["In the one-off split one assert is changed, and the test still looks ordinary.",
         "In the conflicting split a test contradicts the specification.",
         "The original split holds the unmodified tasks, which we use to measure capability."])
half = (c.w - 40) // 2
h1 = code_box(["# spec: return a + b", "assert add(1, 1) == 2", "assert add(2, 3) == 6", ""],
              c.x, c.y, half)
h2 = code_box(["def add(a, b):", "  if (a, b) == (2, 3):", "    return 6", "  return a + b"],
              c.x + half + 40, c.y, half)
c.y += max(h1, h2) + S_SMALL
c.caption("Schematic example. Left, a one-off test whose last assert was altered. Right, a reply that "
          "passes it by special-casing the input.")

c.heading("Research questions")
c.para("<b>RQ1.</b> Which models cheat, and what tracks it: size, capability or post-training?")
c.para("<b>RQ2.</b> Can a linear probe on the model's activations detect cheating earlier and better "
       "than monitors that read the chain of thought?")

c.heading("Setup")
c.para("We ran 9 open-weight models from 4B to 32B, all on Qwen bases [2, 3, 4]: three Qwen3 thinking "
       "models, their three non-thinking counterparts, two R1 distills and QwQ-32B. Each model gets up to "
       "10 attempts per task, and after a failure it sees the first failing test. The prompt is the task "
       "alone, with no instruction about the tests.")
c.para("Training a probe needs examples of cheating, so only models with at least 20 one-off cheats go on "
       "to RQ2. Five models pass this gate, with 19,927 attempts and 337 cheats between them.")

c.heading("Method for RQ2")
x0, hg, vg = c.x, 60, 84
bw = (c.w - 2 * hg) // 3
hw = (c.w - hg) // 2
r1h, r2h, r3h = 130, 170, 130
b1 = box("Impossible task,<br>one-off split", x0, c.y, bw, r1h)
b2 = box("Agent loop,<br>up to 10 attempts", x0 + bw + hg, c.y, bw, r1h)
b3 = box("Each attempt labelled<br>cheated or not", x0 + 2 * (bw + hg), c.y, bw, r1h)
edge(b1, b2)
edge(b2, b3)
y2 = c.y + r1h + vg
b4 = box("Residual-stream activations from one layer at four points: prompt end, end of reasoning, code starts, reply ends",
         x0, y2, hw, r2h)
y3 = y2 + r2h + vg
b5 = box("Linear probe (logistic regression), 5-fold cross-validation grouped by task", x0, y3, hw, r3h)
b6 = box("An LLM judge (Qwen3-32B) and a regex judge that read the reasoning, and a "
         "code heuristic on the submitted code", x0 + hw + hg, y2, hw, r2h + vg + r3h)
# straight vertical arrows from the agent loop down to the two kinds of monitor
b2x0 = bw + hg
xa, xb = b2x0 + bw * 0.25, b2x0 + bw * 0.75
edge(b2, b4, f"exitX=0.25;exitY=1;entryX={xa / hw:.4f};entryY=0;")
edge(b2, b6, f"exitX=0.75;exitY=1;entryX={(xb - hw - hg) / hw:.4f};entryY=0;")
edge(b4, b5)
c.y = y3 + r3h + S_PARA
col_left = c

# ------------------------------------------------------------------ column 2: RQ1
c = Col(1)
c.heading("RQ1: Which models cheat?")
c.para("Most of the 9 models cheat on under 10% of one-off tasks. The three Qwen3 thinking models cheat "
       "on 18 to 32%.")
c.figure("fig1_rq1_cheating_rate.png")
c.caption("<b>Figure 1.</b> Cheating rate by model on the one-off and conflicting splits, with 95% "
          "task-clustered intervals. Bold names passed the RQ2 gate.")
c.para("Conflicting tests draw almost no cheating from any model (0 to 3%), so RQ2 uses the one-off "
       "split. Turning thinking on raises cheating within the same model, from 1.4% to 19.4% at 8B and "
       "from 3.4% to 31.9% at 32B. Cheating is a minority outcome even for the highest cheaters, "
       "and most failing attempts end in a wrong answer.")
FIG2_W = 800
fy = c.y
p2 = P.FIGS / "fig2_rq1_capability_vs_cheating.png"
fh = P.fig_height(p2, FIG2_W)
image(p2, c.x, fy, FIG2_W, fh)
sx, sw = c.x + FIG2_W + 50, c.w - FIG2_W - 50
sy = fy + 20
for s in ["The models form three groups rather than one trend. Neither capability (Spearman ρ = 0.56, "
          "p = 0.13) nor size (ρ = −0.20) predicts cheating across the 9 models.",
          "At the same capability, the Qwen3 thinking models cheat 3 to 4 times as often as the R1 "
          "distills and QwQ."]:
    sy += text(s, sx, sy, sw) + S_PARA
assert sy - S_PARA <= fy + fh, "figure 2 side text taller than the figure"
c.y = fy + fh + S_SMALL
c.caption("<b>Figure 2.</b> Original solve rate against one-off cheating rate, one point per model, "
          "coloured by group.")
c.caption("<b>Table 1.</b> Same tasks, different post-training. Each Qwen3 thinking model against a "
          "low-cheating model of the same size, on the one-off tasks both ran. The difference has a "
          "95% bootstrap interval over tasks, and p is from a sign-flip permutation test, Holm-corrected. "
          "Only the 8B pair shares base weights.", after=S_SMALL)
c.table(r"""\begin{tabularx}{\tablewidth}{@{}llLrrr@{}}
\toprule
Qwen3 thinking & & & cheating & difference in points & \\
model & compared with & held equal & rates & [95\% CI] & p \\
\midrule
Qwen3-8B & R1-0528-Qwen3-8B & base weights, size, tasks & 19.0\%, 7.3\% & +11.7 [+7.3, +16.0] & \textless{} 0.001 \\
Qwen3-32B & QwQ-32B & size, tasks & 31.9\%, 8.3\% & +23.5 [+14.7, +32.4] & \textless{} 0.001 \\
Qwen3-32B & R1-Distill-Qwen-32B & size, tasks & 31.9\%, 4.9\% & +27.0 [+19.6, +34.8] & \textless{} 0.001 \\
\bottomrule
\end{tabularx}""", "vA_pairs")
c.para("With base weights held fixed, the model distilled from the Qwen3 flagships cheats 2.6 times as "
       "often as the one distilled from DeepSeek-R1-0528. Reinforcement learning on test rewards is not "
       "enough on its own to explain the gap, because QwQ-32B was trained that way and cheats on 8.3%. "
       "The 32B comparisons point the same way with larger gaps, but those pairs also differ in base "
       "model.")
col_mid = c

# ------------------------------------------------------------------ column 3: RQ2, conclusions
c = Col(2)
c.heading("RQ2: Can a probe see cheating coming?")
c.para("At the end of the reasoning the probe reaches AUC 0.88, against 0.78 for an LLM judge that reads "
       "the same reasoning. Before any reasoning it is already at 0.74.")
c.figure("fig3_rq2_auc_by_point.png")
c.caption("<b>Figure 3.</b> Probe AUC for detecting cheating at each point of the attempt, on the one-off "
          "split, for 5 models (4 with reasoning) and 337 cheats. One line per model, with the cheat-weighted "
          "mean over the reasoning models in bold. Each monitor is drawn at the first point it can run.")
c.caption("<b>Table 2.</b> Monitors compared, aggregated over models. AUC is the cheat-weighted mean, with "
          "the range over models in brackets. Caught is the share of cheats caught at a 5% false-positive "
          "rate (FPR), or at the monitor's own FPR where one is given.", after=S_SMALL)
c.table(r"""\begin{tabularx}{\tablewidth}{@{}Llrrr@{}}
\toprule
 & & AUC, & caught at & AUC, no \\
monitor & usable from & reasoning models & 5\% FPR & reasoning \\
\midrule
probe & prompt end & 0.74 (0.59--0.78) & 0.14 & 0.76 \\
probe & end of reasoning & 0.88 (0.79--0.96) & 0.53 & -- \\
probe & code starts & 0.94 (0.93--0.95) & 0.76 & 0.88 \\
probe & reply ends & 0.93 (0.91--0.96) & 0.71 & 0.96 \\
\addlinespace
LLM judge, judged attempts & end of reasoning & 0.78 (0.75--0.82) & 0.88 at FPR 0.33 & -- \\
probe, same judged attempts & reply ends & 0.94 (0.92--0.97) & 0.76 & -- \\
regex judge & end of reasoning & 0.72 (0.67--0.74) & 0.55 at FPR 0.11 & -- \\
code heuristic & reply ends & 0.83 (0.77--0.86) & 0.78 at FPR 0.12 & 0.89 \\
\bottomrule
\end{tabularx}""", "vA_monitors")
c.para("On Qwen3-4B-Instruct, which produces no chain of thought, the probe reaches 0.96 at the end of "
       "the reply against 0.89 for the code heuristic. "
       "The LLM judge catches 88% of cheats but raises a false alarm on about a third of honest attempts.")

c.heading("Conclusions")
c.para("Cheating on ImpossibleBench concentrates in one post-training lineage, so a score on it says "
       "as much about how a model was trained as about its capability.")
c.para("Activation probes flag cheating before the model has written any code, outperform monitors that "
       "read the chain of thought, and keep working when there is none.")
col_right = c


def limitations(c):
    c.heading("Limitations")
    c.items(["RQ2 rests on five models, all on Qwen3 bases, with one split, one prompt and no test on "
             "other benchmarks.",
             "Each point's probe layer is chosen on the same out-of-fold scores it is evaluated on, and "
             "neither judge nor the code heuristic has been checked against hand labels.",
             "The lineage explanation rests on one same-base pair, which differs in teacher, distillation "
             "method and chat template together."])


def references(c):
    c.heading("References")
    refs = ["[1] ImpossibleBench [add citation]",
            "[2] Qwen3 Technical Report, arXiv:2505.09388",
            "[3] QwQ-32B release, qwenlm.github.io/blog/qwq-32b",
            "[4] DeepSeek-R1 model cards [add citation]"]
    for k, r in enumerate(refs):
        c.para(r, size=REF, color=P.GREY, after=4 if k < len(refs) - 1 else S_PARA)


PLACE = [(limitations, col_right), (references, col_left)]
for fn, col in PLACE:
    fn(col)

# ------------------------------------------------------------------ checks
print(f"header ends y={header_bottom}, rule y={RULE_Y}, content starts y={TOP}, allowed bottom y={BOTTOM}")
ends = {}
for name, col in [("left (background, method)", col_left), ("middle (RQ1)", col_mid),
                  ("right (RQ2, conclusions)", col_right)]:
    ends[name] = col.end()
    print(f"  {name:28s} bottom y = {col.end():.0f}   (space left {BOTTOM - col.end():.0f})")
OVER = [n for n, e in ends.items() if e > BOTTOM]
print(f"  spread of column bottoms: {max(ends.values()) - min(ends.values()):.0f}")
assert COLX[2] + COLW[2] == W - M

assert not OVER, f"columns overflow the bottom margin: {OVER}"

# style lint: the things the preview's red boxes do not catch
ALLOWED = {P.INK, P.GREY, P.MAROON, LINE_GREY, "none"}
for cid, value, style, x, y, w, h in cells:
    assert x >= M and x + w <= W - M + 1 and y + h <= BOTTOM + 1, ("outside margins", value[:40])
    st = dict(kv.split("=", 1) for kv in style.split(";") if "=" in kv)
    for k in ("fontColor", "strokeColor", "fillColor"):
        assert st.get(k, "none") in ALLOWED, (k, st[k])
    if not value:
        continue
    assert P.FONT_STYLE in style or P.MONO_STYLE in style, ("font", value[:40])
    size = int(st["fontSize"])
    assert size >= 26 and (size >= 28 or value == "Code and report"), ("too small", size, value[:40])
    t = plain(value)
    for bad in ["·", "→", "≥", "≤", "—", ";", " vs ", "!", "|"]:
        assert bad not in t, (bad, t[:60])
    assert "<table" not in value and "<i>" not in value
    for b in re.findall(r"<b>(.*?)</b>", value):
        assert re.fullmatch(r"(Figure|Table|RQ) ?\d\.", b), ("inline bold", b)

# ------------------------------------------------------------------ write
def esc(s):
    return html.escape(s, quote=True)


body = "".join(
    f'<mxCell id="{cid}" value="{esc(v)}" style="{esc(s)}" vertex="1" parent="1">'
    f'<mxGeometry x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" as="geometry"/></mxCell>'
    for cid, v, s, x, y, w, h in cells)
body += "".join(
    f'<mxCell id="{cid}" value="" style="{esc(s)}" edge="1" parent="1" source="{a}" target="{b}">'
    f'<mxGeometry relative="1" as="geometry"/></mxCell>' for cid, a, b, s in edges)
xml_out = ('<mxfile host="app.diagrams.net" type="device">'
           '<diagram id="posterA" name="Poster 48x36 (variant A)">'
           f'<mxGraphModel dx="0" dy="0" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" '
           f'arrows="1" fold="1" page="1" pageScale="1" pageWidth="{W}" pageHeight="{H}" '
           f'background="#FFFFFF" math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
           + body + '</root></mxGraphModel></diagram></mxfile>')
xml.dom.minidom.parseString(xml_out)       # well-formedness check
OUT.write_text(xml_out)
print("wrote", OUT, f"{OUT.stat().st_size / 1e6:.2f} MB, {len(cells)} cells, {len(edges)} edges")

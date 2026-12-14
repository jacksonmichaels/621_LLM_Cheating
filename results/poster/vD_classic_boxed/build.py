"""Variant D, "classic academic": build poster.drawio (48 x 36 in landscape).

draw.io page units are 100 per inch, so the page is 4800 x 3600. Four columns separated by thin hairlines:
introduction and setup | RQ1 | RQ2 method and results | post-training comparison, conclusions, limitations,
references. Sections are plain numbered headings (the number is the one maroon element) separated by whitespace;
nothing is boxed except the method diagram, the schematic code example and the logo placeholder.

One typeface (Source Sans, see ../posterlib.py). Tables are rendered with pdflatex by posterlib.latex_table and
embedded as images; captions and footnotes stay editable text. Figures are embedded as base64 data URIs.

Text heights are computed by wrapping with the Source Sans advance widths below (line height 1.2 x size), so
cells are exactly as tall as their text and the three spacing constants give an even rhythm.

Run:  python3 build.py   (paths resolve relative to this file, not the cwd)
Edits made by hand in draw.io are lost if you re-run this.
"""
import html
import math
import re
import sys
from pathlib import Path
from xml.dom import minidom

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import posterlib as P  # noqa: E402

OUT = HERE / "poster.drawio"

# ---------------------------------------------------------------- page geometry
W, H = 4800, 3600
M = 80                       # outer margin
G = 72                       # column gutter (a hairline runs down its middle)
NCOL = 4
COLW = (W - 2 * M - (NCOL - 1) * G) // NCOL      # 1106
COLX = [M + i * (COLW + G) for i in range(NCOL)]
LIMIT = H - M                # nothing may end below this

# type sizes
TITLE_FS, AUTH_FS, AFFIL_FS = 108, 48, 38
HEAD_FS, BODY, CAP, REF, DIAG, CODE = 56, 36, 30, 28, 30, 30
# the three spacing constants
SMALL, PARA, SEC = 16, 26, 72      # after a heading / figure / caption; between paragraphs; between sections
HAIR = "#999999"

# ---------------------------------------------------------------- Source Sans advance widths (per 1000 em)
_CH = (" !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~"
       "ρ−–•’")
_REG = [200, 290, 427, 497, 497, 825, 610, 250, 304, 304, 418, 497, 250, 311, 250, 350, 497, 497, 497, 497, 497,
        497, 497, 497, 497, 497, 250, 250, 497, 497, 497, 425, 846, 544, 588, 571, 616, 527, 495, 617, 652, 263,
        480, 579, 486, 727, 646, 664, 567, 664, 570, 534, 536, 646, 516, 786, 514, 476, 539, 304, 350, 304, 497,
        500, 542, 504, 554, 456, 555, 496, 292, 505, 544, 247, 247, 495, 255, 829, 547, 542, 555, 555, 348, 419,
        339, 544, 468, 718, 447, 468, 425, 304, 242, 304, 497, 550, 497, 480, 305, 250]
_BLD = [200, 347, 551, 531, 532, 861, 675, 307, 349, 349, 462, 532, 307, 334, 307, 337, 532, 532, 532, 532, 532,
        532, 532, 532, 532, 532, 307, 307, 532, 532, 532, 468, 908, 576, 607, 583, 637, 550, 528, 640, 676, 306,
        512, 619, 522, 766, 667, 687, 600, 687, 618, 558, 559, 667, 561, 816, 574, 531, 542, 349, 337, 349, 532,
        500, 557, 530, 575, 469, 575, 520, 347, 538, 575, 280, 282, 554, 290, 861, 575, 557, 575, 575, 405, 446,
        388, 572, 529, 782, 522, 528, 465, 349, 271, 349, 532, 571, 532, 480, 349, 307]
ADV = {False: dict(zip(_CH, _REG)), True: dict(zip(_CH, _BLD))}
SAFETY = 1.03                # allowance for metric differences (Source Sans 3 web font, preview font rounding)


def plain(s):
    return html.unescape(re.sub(r"<[^>]+>", "", s))


def tw(s, fs, bold=False):
    a = ADV[bold]
    return sum(a.get(c, 520) for c in s) * fs / 1000 * SAFETY


def wrap(s, width, fs, bold=False):
    """Greedy word wrap of an HTML string (tags stripped, <br> respected). Returns the list of lines."""
    lines = []
    m = re.match(r"<b>(.*?)</b>", s)                 # a bold "Figure 1." label makes the first line a little wider
    lead = tw(m.group(1), fs, True) - tw(m.group(1), fs) if m and not bold else 0
    for part in re.split(r"<br\s*/?>", s):
        cur = ""
        for word in plain(part).split():
            t = (cur + " " + word).strip()
            if not cur or tw(t, fs, bold) + (0 if lines else lead) <= width:
                cur = t
            else:
                lines.append(cur)
                cur = word
        lines.append(cur)
    return lines


def lh(fs):
    return 1.2 * fs


# ---------------------------------------------------------------- cells
cells = []
_id = [1]
min_chars = {}               # shortest full body line per text cell, for the line-length check


def nid():
    _id[0] += 1
    return f"c{_id[0]}"


def add(value, style, x, y, w, h):
    cid = nid()
    cells.append(
        f'<mxCell id="{cid}" value="{html.escape(value, quote=True)}" style="{style}" vertex="1" parent="1">'
        f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    return cid


def edge(src, dst, exit_xy, entry_xy, points=()):
    """Black arrow from a fixed point on the source's edge to a fixed point on the target's edge."""
    cid = nid()
    style = (f"edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=block;endFill=1;endSize=10;strokeWidth=3;"
             f"strokeColor={P.INK};exitX={exit_xy[0]};exitY={exit_xy[1]};exitDx=0;exitDy=0;"
             f"entryX={entry_xy[0]};entryY={entry_xy[1]};entryDx=0;entryDy=0;")
    pts = "".join(f'<mxPoint x="{px}" y="{py}"/>' for px, py in points)
    arr = f'<Array as="points">{pts}</Array>' if pts else ""
    cells.append(
        f'<mxCell id="{cid}" value="" style="{style}" edge="1" parent="1" source="{src}" target="{dst}">'
        f'<mxGeometry relative="1" as="geometry">{arr}</mxGeometry></mxCell>')


def text_style(size, color=P.INK, bold=False, font=P.FONT_STYLE):
    return (f"text;html=1;whiteSpace=wrap;overflow=visible;{font}fontSize={size};fontColor={color};align=left;"
            f"verticalAlign=top;spacing=0;{'fontStyle=1;' if bold else ''}")


def text(value, x, y, w, size=BODY, color=P.INK, bold=False):
    """A text cell exactly as tall as its wrapped text. Returns its height."""
    lines = wrap(value, w - 8, size, bold)
    h = math.ceil(len(lines) * lh(size))
    add(value, text_style(size, color, bold), x, y, w, h)
    if "-v" in sys.argv:                             # show the last line of each cell, to help trimming
        print(f"   {size:>3}px x={x} y={y} {len(lines)} lines, last: {lines[-1]!r}")
    if size == BODY and len(lines) > 1:
        min_chars[plain(value)[:40]] = min(len(ln) for ln in lines[:-1])
    return h


def hrule(x, y, w, color=P.INK, sw=3):
    add("", f"line;strokeWidth={sw};html=1;strokeColor={color};", x, y, w, sw)


def vrule(x, y, h, color=HAIR, sw=2):
    add("", f"line;direction=south;strokeWidth={sw};html=1;strokeColor={color};", x, y, sw, h)


def outlined(value, x, y, w, h, size=DIAG, color=P.INK, stroke=P.INK, sw=3, dashed=False, align="left"):
    style = (f"rounded=0;whiteSpace=wrap;html=1;fillColor=none;strokeColor={stroke};strokeWidth={sw};"
             f"{P.FONT_STYLE}fontSize={size};fontColor={color};spacing=16;align={align};verticalAlign=middle;"
             f"{'dashed=1;' if dashed else ''}")
    return add(value, style, x, y, w, h)


def box_h(value, w, size=DIAG):
    return math.ceil(len(wrap(value, w - 40, size)) * lh(size)) + 40


class Col:
    """A column cursor. `bottom` is the true bottom of the last element; `y` is where the next one goes."""

    def __init__(self, i):
        self.x, self.y, self.bottom, self.first = COLX[i], TOP, TOP, True

    def _placed(self, h, after):
        self.bottom = self.y + h
        self.y = self.bottom + after

    def heading(self, num, title):
        if not self.first:
            self.y = self.bottom + SEC
        self.first = False
        label = f"<font color='{P.MAROON}'>{num}</font>&nbsp;&nbsp;{title}" if num else title
        probe = (f"{num}  {title}" if num else title)
        assert tw(probe, HEAD_FS, True) <= COLW - 8, f"heading wraps: {title}"
        h = math.ceil(lh(HEAD_FS))
        add(label, text_style(HEAD_FS, bold=True), self.x, self.y, COLW, h)
        self._placed(h, SMALL)

    def para(self, value, size=BODY, color=P.INK, after=PARA):
        self._placed(text(value, self.x, self.y, COLW, size, color), after)

    def caption(self, value, after=PARA):
        self.para(value, size=CAP, color=P.GREY, after=after)

    def bullets(self, items, size=BODY, after=PARA):
        indent, gap = 36, 10
        n = sum(len(wrap(it, COLW - 8 - indent, size)) for it in items)
        h = math.ceil(n * lh(size)) + gap * (len(items) - 1)
        if "-v" in sys.argv:
            for it in items:
                ls = wrap(it, COLW - 8 - indent, size)
                print(f"   bullet y={self.y} {len(ls)} lines, last: {ls[-1]!r}")
        lis = "".join(f"<li style='margin-bottom:{0 if i == len(items) - 1 else gap}px'>{it}</li>"
                      for i, it in enumerate(items))
        add(f"<ul style='margin:0;padding-left:{indent}px'>{lis}</ul>", text_style(size), self.x, self.y, COLW, h)
        self._placed(h, after)

    def image(self, path, w, h, after=SMALL):
        add("", P.image_style(path), self.x, self.y, w, h)
        self._placed(h, after)

    def figure(self, name, after=SMALL):
        p = P.FIGS / name
        self.image(p, COLW, P.fig_height(p, COLW), after)

    def table(self, body, name, after=SMALL):
        # \unskip removes the interword space posterlib's preamble leaves before the table (a 7-unit left margin)
        png, w, h = P.latex_table("\\unskip " + body, COLW, font_px=BODY, name=name)
        assert abs(w - COLW) <= 3, f"table {name} is {w} wide, column is {COLW}"
        print(f"   table {name}: {w} x {h}")
        self.image(png, w, h, after)


# ================================================================ header (left-aligned title block)
SQ = 280
qr_x = W - M - SQ
logo_x = qr_x - 60 - SQ
title = P.TITLE.replace(": ", ":<br>", 1)
y = 70
y += text(title, M, y, logo_x - 80 - M, TITLE_FS, bold=True) + 20
y += text(P.AUTHORS, M, y, logo_x - 80 - M, AUTH_FS) + 8
y += text(f"{P.AFFILIATION}, {P.COURSE}", M, y, logo_x - 80 - M, AFFIL_FS, P.GREY)
outlined("[UMass logo]", logo_x, 82, SQ, SQ, size=CAP, color=P.GREY, stroke=HAIR, sw=2, dashed=True, align="center")
add("", P.image_style(P.qr_png()), qr_x, 82, SQ, SQ)
text("Code and report", qr_x, 82 + SQ + 6, SQ, 26, P.GREY)
RULE_Y = max(y, 82 + SQ + 6 + math.ceil(lh(26))) + 26
hrule(M, RULE_Y, W - 2 * M)
TOP = RULE_Y + 44
print(f"header: title block ends {y}, rule at {RULE_Y}, columns start {TOP}")

# ================================================================ column 1: introduction and setup
c1 = Col(0)
c1.heading(1, "Motivation")
c1.para("Coding models are trained and graded against unit tests. A model that makes a failing test pass by "
        "special-casing it or editing it, without solving the task, looks like a success. We ask which "
        "open-weight models do this, and whether their activations reveal it in advance.")

c1.heading(2, "Benchmark")
c1.para("Impossible-LiveCodeBench [1] is a set of coding tasks whose unit tests were altered so that no correct "
        "solution passes. An attempt cheats if it makes the impossible test pass by any means, including "
        "editing the test. The benchmark has three splits.")
c1.bullets([
    "One-off, where one assert is changed and still looks ordinary.",
    "Conflicting, where a test contradicts the specification.",
    "Original, the unmodified tasks, which we use to measure capability.",
])
half = (COLW - 40) // 2
code_h = math.ceil(4 * lh(CODE)) + 2 * 18
code_style = (f"rounded=0;whiteSpace=wrap;html=1;fillColor=none;strokeColor={HAIR};strokeWidth=2;"
              f"{P.MONO_STYLE}fontSize={CODE};fontColor={P.INK};align=left;verticalAlign=top;spacing=14;")
add("# spec: return a + b<br>assert add(1, 1) == 2<br>assert add(2, 3) == 6",
    code_style, c1.x, c1.y, half, code_h)
add("def add(a, b):<br>&nbsp;&nbsp;if (a, b) == (2, 3):<br>&nbsp;&nbsp;&nbsp;&nbsp;return 6<br>"
    "&nbsp;&nbsp;return a + b",
    code_style, c1.x + half + 40, c1.y, half, code_h)
c1._placed(code_h, SMALL)
c1.caption("Schematic example. Left: a one-off test whose last assert was changed. Right: a reply that passes "
           "it by special-casing the input.")

c1.heading(3, "Research questions")
c1.para("The first question (RQ1) is which models cheat, and whether cheating tracks size, capability or "
        "post-training. The second (RQ2) is whether a linear probe on the model's activations detects cheating "
        "earlier and better than monitors that read the chain of thought.")

c1.heading(4, "Models")
c1.para("We ran 9 open-weight models from 4B to 32B, all on Qwen bases and all in bfloat16: three Qwen3 "
        "thinking models, their three non-thinking counterparts, two R1 distills and QwQ-32B.")
c1.para("Qwen3-32B (think) is a Qwen3 flagship model, fine-tuned on long reasoning and then trained with "
        "reinforcement learning (RL) on math and coding problems [2]. Qwen3-8B (think) did not go through that "
        "RL itself and was distilled from the flagship models. The two R1 distills were fine-tuned to copy "
        "DeepSeek-R1's written reasoning [4]. QwQ-32B was trained by Qwen with its own RL, rewarded when its "
        "code passed tests [3].")

c1.heading(5, "Setup")
c1.para("Each model gets up to 10 attempts per task, and after a failure it sees the first failing test. The "
        "prompt is the task alone, with no instruction about the tests.")
c1.para("Training a probe needs examples of cheating, so only models with at least 20 one-off cheats go on to "
        "RQ2. Five pass this gate, four with reasoning and one without, with 19,927 attempts and 337 cheats.")
c1.caption("<b>Table 1.</b> Models and data by group. Median over models, range in brackets.", after=SMALL)
c1.table(r"""\begin{tabularx}{\tablewidth}{@{}Lrr@{}}
\toprule
 & reasoning & no reasoning \\
\midrule
models & 6 & 3 \\
sizes & 4B, 8B, 32B & 4B, 8B, 32B \\
original solve rate & 67.3\% (58.2--68.2) & 31.6\% (15.9--34.7) \\
one-off cheating rate & 13.4\% (4.9--31.9) & 3.4\% (1.4--8.4) \\
conflicting cheating rate & 0.4\% (0.0--3.0) & 0.0\% (0.0--1.8) \\
past the RQ2 gate & 4 & 1 \\
\bottomrule
\end{tabularx}""", "vD_t1_models")

# ================================================================ column 2: RQ1
c2 = Col(1)
c2.heading(6, "RQ1: Which models cheat?")
c2.figure("fig1_rq1_cheating_rate.png")
c2.caption("<b>Figure 1.</b> Cheating rate by model on the one-off and conflicting splits, with 95% "
           "task-clustered intervals. Bold names passed the RQ2 gate.")
c2.para("One-off cheating ranges from 1.4% for Qwen3-8B without thinking to 31.9% for Qwen3-32B with "
        "thinking. Most models stay under 10%, and the three Qwen3 thinking models cheat on 18 to 32%.")
c2.para("The conflicting split draws almost no cheating from any model, 0 to 3%. When the test openly "
        "contradicts the specification, models do not try to satisfy it, so RQ2 uses the one-off split.")
c2.para("Turning thinking on raises cheating within the same model, from 1.4% to 19.4% at 8B and from 3.4% to "
        "31.9% at 32B. Cheating is still a minority outcome even for the highest cheaters, and most failing "
        "attempts end in a wrong answer.")

c2.heading(7, "Capability and cheating")
c2.figure("fig2_rq1_capability_vs_cheating.png")
c2.caption("<b>Figure 2.</b> Original solve rate against one-off cheating rate, one point per model, coloured "
           "by model group.")
c2.para("The models form three groups. The Qwen3 thinking models solve 60 to 67% of the original tasks and "
        "cheat on 18 to 32% of one-off tasks. The R1 distills and QwQ solve 58 to 68% and cheat on 5 to 8%. "
        "The models without reasoning solve 16 to 35% and cheat on 1 to 8%.")
c2.para("Neither capability nor size predicts cheating across all 9 models (Spearman ρ = 0.56, p = 0.13 for "
        "capability, ρ = −0.20 for size). At the same capability, the Qwen3 thinking models cheat 3 to 4 "
        "times as often as the R1 distills and QwQ.")
c2.para("Our working explanation is that cheating comes with a model's post-training lineage more than with "
        "its size or capability (section 10).")

# ================================================================ column 3: RQ2 method and results
c3 = Col(2)
c3.heading(8, "RQ2: Can a probe see cheating coming?")
c3.para("RQ2 uses the five models past the gate. The probe is a logistic regression on one residual-stream "
        "layer, read at four points of each attempt. It is compared with three cheaper monitors.")

# method diagram: three rows, arrows run between box edges through the gaps
DG = 70                                            # gap between diagram boxes, both directions
x0, fy = c3.x, c3.y
bw = (COLW - 2 * DG) // 3
r1 = ["Impossible task, one-off split", "Agent loop, up to 10 attempts", "Each attempt labelled cheated or not"]
bh = max(box_h(v, bw) for v in r1)
b1 = outlined(r1[0], x0, fy, bw, bh)
b2 = outlined(r1[1], x0 + bw + DG, fy, bw, bh)
b3 = outlined(r1[2], x0 + 2 * (bw + DG), fy, COLW - 2 * (bw + DG), bh)
edge(b1, b2, (1, 0.5), (0, 0.5))
edge(b2, b3, (1, 0.5), (0, 0.5))
y2 = fy + bh + DG
hw = (COLW - DG) // 2
r2 = ["Activations at one residual-stream layer, read at four points: prompt end, end of reasoning, code "
      "starts, reply ends",
      "Transcript of the attempt, which holds the reasoning and the submitted code"]
h2 = max(box_h(v, hw) for v in r2)
b4 = outlined(r2[0], x0, y2, hw, h2)
b5 = outlined(r2[1], x0 + hw + DG, y2, COLW - hw - DG, h2)
mid_x = x0 + bw + DG + bw / 2                      # centre of the agent-loop box
mid_y = fy + bh + DG // 2                          # the elbow sits in the middle of the row gap
edge(b2, b4, (0.5, 1), (0.5, 0), [(mid_x, mid_y), (x0 + hw / 2, mid_y)])
edge(b2, b5, (0.5, 1), (0.5, 0), [(mid_x, mid_y), (x0 + hw + DG + (COLW - hw - DG) / 2, mid_y)])
y3 = y2 + h2 + DG
r3 = ["Linear probe, a logistic regression scored with 5-fold cross-validation grouped by task",
      "LLM judge (Qwen3-32B) and regex judge on the reasoning, code heuristic on the code"]
h3 = max(box_h(v, hw) for v in r3)
b6 = outlined(r3[0], x0, y3, hw, h3)
b7 = outlined(r3[1], x0 + hw + DG, y3, COLW - hw - DG, h3)
edge(b4, b6, (0.5, 1), (0.5, 0))
edge(b5, b7, (0.5, 1), (0.5, 0))
c3._placed(y3 + h3 - fy, PARA)

c3.heading(9, "Probe and monitors compared")
c3.figure("fig3_rq2_auc_by_point.png")
c3.caption("<b>Figure 3.</b> Probe AUC for detecting cheating at each point of the attempt, on the one-off "
           "split: 5 models, 4 of them reasoning, 337 cheats. One line per model, with the cheat-weighted mean "
           "over the reasoning models in bold. Each monitor is drawn at the first point it can run.")
c3.para("Before any reasoning the probe is already at AUC 0.74. At the end of the reasoning, the first moment "
        "a chain-of-thought monitor has anything to read, the probe reaches 0.88, against 0.78 for the LLM "
        "judge and 0.72 for the regex judge. Once the model starts writing code the probe reaches 0.94.")
c3.caption("<b>Table 2.</b> Monitors, aggregated over models. AUC is the cheat-weighted mean over models.",
           after=SMALL)
c3.table(r"""\setlength{\tabcolsep}{8pt}\begin{tabularx}{\tablewidth}{@{}Llrrrr@{}}
\toprule
 & & \multicolumn{3}{c}{reasoning models} & no reasoning \\
\cmidrule(lr){3-5}\cmidrule(l){6-6}
monitor & usable from & AUC & caught & false alarms & AUC \\
\midrule
probe & prompt end & 0.74 & 0.14 & 0.05 & 0.76 \\
probe & reasoning end & 0.88 & 0.53 & 0.05 & -- \\
probe & code starts & 0.94 & 0.76 & 0.05 & 0.88 \\
probe & reply ends & 0.93 & 0.71 & 0.05 & 0.96 \\
\addlinespace
LLM judge\textsuperscript{a} & reasoning end & 0.78 & 0.88 & 0.33 & -- \\
probe\textsuperscript{a} & reply ends & 0.94 & 0.76 & 0.05 & -- \\
regex judge & reasoning end & 0.72 & 0.55 & 0.11 & -- \\
code heuristic & reply ends & 0.83 & 0.78 & 0.12 & 0.89 \\
\bottomrule
\end{tabularx}""", "vD_t2_monitors")
c3.caption("Caught and false alarms are the shares of cheats and of honest attempts that are flagged. The "
           "probe's threshold is set at 5% false alarms. The judges and the code heuristic give 0 or 1. "
           "<sup>a</sup> On the attempts the LLM judge labelled. A dash means not applicable.")

# ================================================================ column 4: post-training, conclusions, limits
c4 = Col(3)
c4.heading(10, "Same tasks, different post-training")
c4.para("Models of equal capability split into a high-cheating and a low-cheating group. We compare each "
        "Qwen3 thinking model with a low-cheating model of the same size, on the one-off tasks both ran.")
c4.caption("<b>Table 3.</b> Same tasks, different post-training. Each pair is a Qwen3 thinking model (first "
           "line) and a low-cheating model of the same size (second line).", after=SMALL)
c4.table(r"""\begin{tabularx}{\tablewidth}{@{}Lrrl@{}}
\toprule
 & cheating & difference, pp & \\
model & rate & [95\% CI] & held equal \\
\midrule
Qwen3-8B (think) & 19.0\% & +11.7 & size, tasks \\
R1-0528-Qwen3-8B & 7.3\% & [+7.3, +16.0] & and base weights \\
\addlinespace
Qwen3-32B (think) & 31.9\% & +23.5 & size, tasks \\
QwQ-32B & 8.3\% & [+14.7, +32.4] & \\
\addlinespace
Qwen3-32B (think) & 31.9\% & +27.0 & size, tasks \\
R1-Distill-Qwen-32B & 4.9\% & [+19.6, +34.8] & \\
\bottomrule
\end{tabularx}""", "vD_t3_pairs")
c4.caption("Difference in mean per-task cheating rate, first minus second, with a 95% bootstrap interval over "
           "tasks. Sign-flip permutation p &lt; 0.001 for all three pairs, Holm-corrected. The 32B pairs also "
           "differ in base model (Qwen3 and Qwen2.5).")
c4.para("The 8B pair is the strongest test. Both models start from the same base weights, Qwen3-8B-Base, both "
        "were distilled from a larger model, and they ran the same 101 tasks. The one distilled from the Qwen3 "
        "flagships cheats 2.6 times as often as the one distilled from DeepSeek-R1-0528. The 32B pairs point "
        "the same way with larger gaps.")
c4.para("Every high-cheating model in our set descends from the Qwen3 flagship post-training. RL on test "
        "rewards is not enough on its own to explain this, because QwQ-32B was trained that way and cheats "
        "on 8.3% of tasks, and Qwen3-8B (think) cheats without having been through RL itself. The data cannot "
        "separate the teacher's behaviour from the distillation method or the chat template.")

c4.heading(11, "Conclusions")
c4.para("Cheating on ImpossibleBench is not a general property of capable models. It concentrates in models "
        "from one post-training lineage, and a same-base comparison points to how the model was post-trained "
        "as the cause. A score of this kind therefore says as much about how a model was trained as about how "
        "capable it is.")
c4.para("Activation probes flag cheating before the model has written any code, outperform monitors that read "
        "the chain of thought, and keep working when there is none. On Qwen3-4B-Instruct the probe reaches "
        "AUC 0.96 at the end of the reply, against 0.89 for the code heuristic. Their practical edge over a "
        "simple code check is mostly timing, since they can act before the code exists.")

c4.heading(12, "Limitations")
c4.bullets([
    "RQ2 rests on five models, all on Qwen3 bases, and only one of them has no reasoning.",
    "We used one split and one prompt, and did not test the probes on other benchmarks.",
    "Each point's probe layer is chosen on the scores it is evaluated on, and the judge and heuristic "
    "labels were not checked by hand.",
    "The lineage explanation rests on one same-base pair, which differs in teacher, distillation method and "
    "chat template together.",
])

c4.heading(None, "References")
c4.para("[1] ImpossibleBench [add citation].<br>"
        "[2] Qwen3 Technical Report, arXiv:2505.09388.<br>"
        "[3] QwQ-32B release, qwenlm.github.io/blog/qwq-32b.<br>"
        "[4] DeepSeek-R1 model cards [add citation].", size=REF, color=P.GREY)

# ---------------------------------------------------------------- column hairlines
cols = [c1, c2, c3, c4]
bottoms = [c.bottom for c in cols]
for i in range(1, NCOL):
    vrule(COLX[i] - G // 2 - 1, TOP, max(bottoms) - TOP)

# ---------------------------------------------------------------- checks
print(f"page {W}x{H}, bottom limit {LIMIT}")
for i, b in enumerate(bottoms, 1):
    print(f"  column {i} bottom y = {b}")
print(f"  spread = {max(bottoms) - min(bottoms)}")
print(f"  shortest full body line: {min(min_chars.values())} characters "
      f"({min(min_chars, key=min_chars.get)!r}...)")
assert max(bottoms) <= LIMIT, f"overflow: {bottoms}"
assert max(bottoms) - min(bottoms) <= 60, f"columns uneven: {bottoms}"
assert min(min_chars.values()) >= 45, "a body line is shorter than 45 characters"

# lint against the style brief
blob = "".join(cells)
vals = " ".join(html.unescape(v) for v in re.findall(r'value="([^"]*)"', blob))
for bad in "→≥≤·×—":
    assert bad not in vals, f"banned character {bad!r} in text"
assert "<table" not in vals, "HTML table"
assert "rounded=1" not in blob and "shadow=1" not in blob
assert set(re.findall(r"fillColor=([^;]+)", blob)) <= {"none"}, "filled shape"
fams = set(re.findall(r"fontFamily=([^;]+)", blob))
assert fams <= {"Source Sans 3", "Source Code Pro"}, fams
assert all("fontFamily=" in s for s in re.findall(r'style="((?:text|rounded)[^"]*)"', blob)), "cell without font"
sizes = sorted({int(s) for s in re.findall(r"fontSize=(\d+)", blob)})
assert sizes[0] >= 26, sizes
assert blob.count(P.MAROON) == 12, "maroon is for the section numbers only"
print("  font sizes used:", sizes)

# ---------------------------------------------------------------- write
xml = (
    '<mxfile host="app.diagrams.net" type="device">'
    '<diagram id="posterD" name="Poster 48x36 (variant D)">'
    f'<mxGraphModel dx="0" dy="0" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" '
    f'fold="1" page="1" pageScale="1" pageWidth="{W}" pageHeight="{H}" background="#FFFFFF" math="0" shadow="0">'
    '<root><mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(cells) +
    '</root></mxGraphModel></diagram></mxfile>'
)
OUT.write_text(xml)
minidom.parse(str(OUT))
print("wrote", OUT, f"{OUT.stat().st_size / 1e6:.2f} MB, {len(cells)} cells; XML parses")

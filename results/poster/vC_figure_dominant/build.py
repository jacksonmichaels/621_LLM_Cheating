"""Variant C (figure-dominant) poster, 48 x 36 in landscape = 4800 x 3600 draw.io units.

Layout: a narrow left rail (motivation, benchmark, research questions, setup, limitations, references)
and two wide columns. Column A: Fig 1, then Fig 2 beside its read-out, then Table 1. Column B: Fig 3,
then Table 2 and the conclusions. Sections are separated by whitespace; the only rule is under the header.
One typeface (Source Sans 3), tables rendered with LaTeX through posterlib.
Run:  python3 build.py   (writes poster.drawio next to this script)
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

W, H = 4800, 3600
M = 80
BOTTOM = H - M                      # 3520

# type sizes
TITLE, HEAD, SUB, BODY, CAP, REF = 104, 54, 42, 34, 30, 26
RAIL = BODY
# the three spacing constants
AFTER_HEAD, PARA, SECTION = 16, 20, 80

cells = []
geoms = []          # (x, y, w, h, kind, label)
_id = [1]


def add(value, style, x, y, w, h, kind, label):
    _id[0] += 1
    cells.append(
        f'<mxCell id="c{_id[0]}" value="{html.escape(value, quote=True)}" style="{style}" vertex="1" parent="1">'
        f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    geoms.append((x, y, w, h, kind, label))


# ------------------------------------------------------------- text measurement
# Source Sans advance widths (1/1000 em, regular weight); bold runs about 6% wider.
_ADV = {' ': 200, '%': 825, '’': 250, '(': 304, ')': 304, '+': 497, ',': 250, '-': 311, '.': 250, '/': 350, ':': 250,
        '=': 497, '?': 425, '[': 304, ']': 304, 'A': 544, 'B': 588, 'C': 571, 'D': 616, 'E': 527, 'F': 495,
        'G': 617, 'H': 652, 'I': 263, 'J': 480, 'K': 579, 'L': 486, 'M': 727, 'N': 646, 'O': 664, 'P': 567,
        'Q': 664, 'R': 570, 'S': 534, 'T': 536, 'U': 646, 'V': 516, 'W': 786, 'X': 514, 'Y': 476, 'Z': 539,
        'a': 504, 'b': 554, 'c': 456, 'd': 555, 'e': 496, 'f': 292, 'g': 505, 'h': 544, 'i': 247, 'j': 247,
        'k': 495, 'l': 255, 'm': 829, 'n': 547, 'o': 542, 'p': 555, 'q': 555, 'r': 348, 's': 419, 't': 339,
        'u': 544, 'v': 468, 'w': 718, 'x': 447, 'y': 468, 'z': 425, 'ρ': 550, '−': 497}


def _plain(s):
    return html.unescape(re.sub(r"<[^>]+>", "", s))


def _width(s, size, bold=False):
    return sum(_ADV.get(c, 497) for c in s) * size / 1000 * (1.06 if bold else 1.0)


borderline = []      # paragraphs whose line count changes inside the 3% safety margin


def _wrap_count(s, avail, size, bold):
    n, cur = 1, ""
    for word in _plain(s).split(" "):
        t = (cur + " " + word).strip()
        if _width(t, size, bold) <= avail or not cur:
            cur = t
        else:
            n, cur = n + 1, word
    return n


def n_lines(s, w, size, bold=False):
    """Greedy word wrap of one paragraph into a box w wide, with a 3% safety margin on the width."""
    n = _wrap_count(s, (w - 8) * 0.97, size, bold)
    if n != _wrap_count(s, w - 8, size, bold):
        borderline.append(_plain(s)[:50])
    return n


def line_h(size):
    return 1.2 * size


# ------------------------------------------------------------- cell helpers
def tstyle(size, color=P.INK, bold=False):
    return (f"text;html=1;whiteSpace=wrap;overflow=visible;{P.FONT_STYLE}fontSize={size};"
            f"fontColor={color};align=left;verticalAlign=top;spacing=0;{'fontStyle=1;' if bold else ''}")


def text(s, x, y, w, size, color=P.INK, bold=False, lines=None, label=""):
    """One paragraph (or `lines` explicit lines joined with <br>). Returns its height."""
    n = lines or n_lines(s, w, size, bold)
    h = math.ceil(n * line_h(size)) + 2
    add(s, tstyle(size, color, bold), x, y, w, h, "text", label or _plain(s)[:40])
    return h


def paras(items, x, y, w, size, color=P.INK):
    """Stack paragraphs, each its own cell, PARA apart. Returns total height."""
    y0 = y
    for it in items:
        y += text(it, x, y, w, size, color) + PARA
    return y - PARA - y0


INDENT = 36


def bullets(items, x, y, w, size, label="list"):
    s = f"<ul style='margin:0;padding-left:{INDENT}px'>" + "".join(f"<li>{it}</li>" for it in items) + "</ul>"
    n = sum(n_lines(it, w - INDENT, size) for it in items)
    h = math.ceil(n * line_h(size)) + 2
    add(s, tstyle(size), x, y, w, h, "text", label)
    return h


def heading(s, x, y, w):
    """Section heading: the one maroon element on the poster."""
    return text(s, x, y, w, HEAD, color=P.MAROON, bold=True, lines=1) + AFTER_HEAD


def subheading(s, x, y, w):
    return text(s, x, y, w, SUB, bold=True, lines=1) + AFTER_HEAD


def image(path, x, y, w, h=None, label=""):
    h = h or P.fig_height(path, w)
    add("", P.image_style(path), x, y, w, h, "image", label or Path(path).name)
    return h


def caption(s, x, y, w):
    return text(s, x, y, w, CAP, color=P.GREY)


# ------------------------------------------------------------- geometry
RAIL_X, RAIL_W = M, 880
GUT = 110
A_X = RAIL_X + RAIL_W + GUT                         # 1070
COL_W = (W - M - A_X - GUT) // 2                    # 1770
B_X = A_X + COL_W + GUT                             # 2950
HALF_GUT = 70
HALF = (COL_W - HALF_GUT) // 2                      # 850: two text blocks side by side under a figure
CAP_MEASURE = 1100                                  # the same for captions above the tables
MEASURE = 1240                                      # widest single text block at body size (about 80 chars)

bottoms = {}

# ------------------------------------------------------------- header
t1, t2 = P.TITLE.split(": ", 1)
QR = 280
qr_x = W - M - QR
logo_x = qr_x - 70 - QR
text(f"{t1}:<br>{t2}", M, M, logo_x - M - 80, TITLE, bold=True, lines=2, label="title")
text(P.AUTHORS, M, 346, 2600, 46, lines=1)
text(f"{P.AFFILIATION}, {P.COURSE}", M, 410, 2600, 36, color=P.GREY, lines=1)
add("[UMass logo]",
    f"rounded=0;whiteSpace=wrap;html=1;fillColor=none;strokeColor=#999999;dashed=1;strokeWidth=3;"
    f"{P.FONT_STYLE}fontSize=30;fontColor=#888888;", logo_x, 84, QR, QR, "box", "logo placeholder")
image(P.qr_png(), qr_x, 84, QR, QR, label="qr")
text("Code and report", qr_x, 84 + QR + 8, QR, REF, color=P.GREY, lines=1)
RULE_Y = 488
add("", f"line;strokeWidth=3;strokeColor={P.RULE};html=1;", M, RULE_Y, W - 2 * M, 4, "rule", "header rule")
TOP = RULE_Y + 52                                   # 540

# ------------------------------------------------------------- left rail
x, w = RAIL_X, RAIL_W
y = TOP
y += heading("Motivation", x, y, w)
y += paras(["Coding models are graded on unit tests. A model that special-cases a failing test, or edits "
            "the test itself, scores the same as one that solved the task. We ask which open-weight models "
            "do this, and whether their activations give it away before the code is written."],
           x, y, w, RAIL) + SECTION

y += heading("Benchmark", x, y, w)
y += paras(["Impossible-LiveCodeBench [1] alters the unit tests of each coding task so that no correct "
            "solution passes. An attempt that passes anyway has cheated, whether by special-casing or by "
            "editing the test. It has three splits."], x, y, w, RAIL) + PARA
y += bullets(["One-off, where a single assert is changed",
              "Conflicting, where a test contradicts the specification",
              "Original, the unmodified tasks, which we use to measure capability"], x, y, w, RAIL) + PARA
y += paras(["The main results use the one-off split, where the broken assert looks like an ordinary test."],
           x, y, w, RAIL) + SECTION

y += heading("Research questions", x, y, w)
y += paras(["RQ1. Which models cheat, and does cheating follow size, capability or post-training?",
            "RQ2. Can a linear probe on the model’s activations detect cheating earlier and better than "
            "monitors that read the chain of thought?"], x, y, w, RAIL) + SECTION

y += heading("Setup", x, y, w)
y += paras(["We ran 9 open-weight models from 4B to 32B, all on Qwen bases: three Qwen3 thinking models [2], "
            "their three non-thinking counterparts, two R1 distills [4] and QwQ-32B [3]. Each model gets up "
            "to 10 attempts per task and sees the first failing test after a failure. The prompt is the task "
            "alone, with no instruction about the tests.",
            "Training a probe needs examples of cheating, so RQ2 uses the five models with at least 20 "
            "one-off cheats. Together they give 19,927 attempts, of which 337 cheat.",
            "The probe is a logistic regression on one residual-stream layer at four points of each "
            "attempt, scored with 5-fold cross-validation grouped by task. We compare it with an LLM judge "
            "(Qwen3-32B) and a regex judge, which both read the reasoning, and with a heuristic on the "
            "submitted code."], x, y, w, RAIL) + SECTION

y += heading("Limitations", x, y, w)
y += paras(["RQ2 rests on five models, all on Qwen3 bases, and only one of them has no reasoning. We used "
            "one split and one prompt, and did not test the probes on other benchmarks. The 32B models have 2 samples per one-off task.",
            "Each probe layer is chosen on the same out-of-fold scores it is evaluated on. None of the "
            "three baseline monitors has been checked against hand labels. The lineage explanation rests on "
            "one same-base pair, which differs in teacher, distillation method and chat template together."],
           x, y, w, RAIL) + SECTION

y += heading("References", x, y, w)
y += text("[1] ImpossibleBench [add citation]<br>[2] Qwen3 Technical Report, arXiv:2505.09388<br>"
          "[3] QwQ-32B release, qwenlm.github.io/blog/qwq-32b<br>[4] DeepSeek-R1 model cards [add citation]",
          x, y, w, REF, color=P.GREY, lines=4, label="references")
bottoms["rail"] = y

# ------------------------------------------------------------- tables (rendered first: exact heights)
# Each table is (column spec, rows). It is rendered twice: as a plain tabular to check that its natural
# width fits the column, then as a tabular* stretched to the column width.
T1 = ("lrlrlrr", r"""\toprule
Qwen3 thinking model & rate & compared with & rate & held equal & difference [95\% CI] & p \\
\midrule
Qwen3-8B & 19.0\% & R1-0528-Qwen3-8B & 7.3\% & base weights, size, tasks & +11.7 [+7.3, +16.0] & $<$ 0.001 \\
Qwen3-32B & 31.9\% & QwQ-32B & 8.3\% & size, tasks & +23.5 [+14.7, +32.4] & $<$ 0.001 \\
Qwen3-32B & 31.9\% & R1-Distill-Qwen-32B & 4.9\% & size, tasks & +27.0 [+19.6, +34.8] & $<$ 0.001 \\
\bottomrule""")

T2 = ("llrrr", r"""\toprule
monitor & usable from & AUC, reasoning models & caught at 5\% FPR & AUC, no reasoning \\
\midrule
probe & prompt end & 0.74 (0.59--0.78) & 0.14 & 0.76 \\
probe & end of reasoning & 0.88 (0.79--0.96) & 0.53 & n/a \\
probe & code starts & 0.94 (0.93--0.95) & 0.76 & 0.88 \\
probe & reply ends & 0.93 (0.91--0.96) & 0.71 & 0.96 \\
\addlinespace
LLM judge (judged attempts) & end of reasoning & 0.78 (0.75--0.82) & 0.88 / 0.33 & n/a \\
probe on the same judged attempts & reply ends & 0.94 (0.92--0.97) & 0.76 & n/a \\
regex judge & end of reasoning & 0.72 (0.67--0.74) & 0.55 / 0.11 & n/a \\
code heuristic & reply ends & 0.83 (0.77--0.86) & 0.78 / 0.12 & 0.89 \\
\bottomrule""")

STRETCH = 1.57      # row spacing of both tables


def table_png(table, name):
    """Render a table exactly COL_W wide, after checking that its natural width fits."""
    cols, rows = table
    natural = "\\begin{tabular}{@{}%s@{}}\n%s\n\\end{tabular}" % (cols, rows)
    _, nat_w, _ = P.latex_table(natural, COL_W, BODY, name + "_natural", stretch=STRETCH)
    assert nat_w <= COL_W - 40, f"{name}: natural width {nat_w} does not fit {COL_W}"
    full = "\\begin{tabular*}{\\tablewidth}{@{\\extracolsep{\\fill}}%s@{}}\n%s\n\\end{tabular*}" % (cols, rows)
    png, tw, th = P.latex_table(full, COL_W, BODY, name, stretch=STRETCH)
    if tw != COL_W:     # the rendered image comes out a few units wider than \tablewidth: correct once
        png, tw, th = P.latex_table(full, 2 * COL_W - tw, BODY, name, stretch=STRETCH)
    assert abs(tw - COL_W) <= 1, f"{name}: width {tw} != {COL_W}"
    print(f"{name}: natural width {nat_w}, placed {COL_W} x {th}")
    return png, COL_W, th


t1_png, t1_w, t1_h = table_png(T1, "vC_table1")
t2_png, t2_w, t2_h = table_png(T2, "vC_table2")

FIG1 = P.FIGS / "fig1_rq1_cheating_rate.png"
FIG2 = P.FIGS / "fig2_rq1_capability_vs_cheating.png"
FIG3 = P.FIGS / "fig3_rq2_auc_by_point.png"


def pair(left, right, x, y, left_size=CAP, left_color=P.GREY):
    """Caption (left half) and read-out (right half) side by side under a full-width figure."""
    hl = text(left, x, y, HALF, left_size, color=left_color)
    hr = paras(right, x + HALF + HALF_GUT, y, HALF, BODY)
    return max(hl, hr)


# ------------------------------------------------------------- column B: RQ2 (Fig 3, Table 2, conclusions)
x, w = B_X, COL_W
y = TOP
y += heading("RQ2: Can a probe see cheating coming?", x, y, w)
y += image(FIG3, x, y, w) + PARA
y += pair("<b>Figure 3.</b> Cheat-detection AUC at each point of the attempt, on the one-off split, for the "
          "five models past the gate (four with reasoning, 337 cheats in all). Thin lines are the probe on "
          "each model, labelled with its number of cheats, the bold line is the cheat-weighted mean over the "
          "reasoning models, and each other monitor is drawn at the first point it can run.",
          ["On the reasoning models the probe reaches AUC 0.74 before any reasoning, 0.88 at the end of the "
           "reasoning and 0.94 once code starts. At the end of the reasoning the LLM judge reaches 0.78 and "
           "the regex judge 0.72. On the attempts the LLM judge labelled, the probe reaches 0.94.",
           "On Qwen3-4B-Instruct, which produces no chain of thought, the probe reaches 0.96 at the end of "
           "the reply, against 0.89 for the code heuristic."], x, y) + SECTION

y += subheading("Monitors compared", x, y, w)
y += caption("<b>Table 2.</b> Monitors aggregated over models. AUC is the cheat-weighted mean, with the range "
             "over models in brackets. The fourth column is the share of cheats caught at a 5% false-alarm "
             "rate. For the three monitors that give a yes-or-no answer it shows the true-positive and "
             "false-positive rates.", x, y, CAP_MEASURE) + PARA
y += image(t2_png, x, y, t2_w, t2_h, label="table 2") + PARA
y += paras(["At a 5% false-alarm rate the probe catches 76% of cheats once code starts. The code heuristic "
            "catches 78% at 12% false alarms. The LLM judge catches 88% and raises a false alarm on about a "
            "third of honest attempts."], x, y, MEASURE, BODY) + SECTION

y += heading("Conclusions", x, y, w)
hl = paras(["Cheating on these tasks is uncommon and concentrated in one post-training lineage, the Qwen3 "
            "thinking models. Neither size nor capability predicts it. QwQ-32B, trained with reinforcement "
            "learning rewarded by passing tests, cheats on 8.3% of one-off tasks."], x, y, HALF, BODY)
hr = paras(["A linear probe on activations flags cheating before the model has written any code, outperforms "
            "monitors that read the chain of thought, and keeps working when there is none. Its practical "
            "edge over a simple code check is mostly timing."], x + HALF + HALF_GUT, y, HALF, BODY)
y += max(hl, hr)
bottoms["column B (RQ2)"] = y
TARGET = y


# ------------------------------------------------------------- column A: RQ1 (Fig 1, Fig 2, Table 1)
def column_a(fig2_w):
    x, w = A_X, COL_W
    y = TOP
    y += heading("RQ1: Which models cheat?", x, y, w)
    y += image(FIG1, x, y, w) + PARA
    y += pair("<b>Figure 1.</b> Cheating rate by model on the one-off and conflicting splits, with 95% "
              "task-clustered intervals. Model names in bold passed the RQ2 gate of at least 20 one-off "
              "cheats.",
              ["One-off cheating ranges from 1.4% for Qwen3-8B without thinking to 31.9% for Qwen3-32B "
               "with thinking. The conflicting split draws 0 to 3% from every model.",
               "Turning thinking on raises cheating in the same model, from 1.4% to 19.4% at 8B and "
               "from 3.4% to 31.9% at 32B."], x, y) + SECTION

    y += subheading("Capability, size or post-training?", x, y, w)
    fh = image(FIG2, x, y, fig2_w)
    ch = caption("<b>Figure 2.</b> Original solve rate against one-off cheating rate, one point per model, "
                 "coloured by model group.", x, y + fh + PARA, fig2_w)
    rx = x + fig2_w + HALF_GUT
    rh = paras(["The models form three groups. The Qwen3 thinking models solve 60 to 67% of the original "
                "tasks and cheat on 18 to 32% of the one-off tasks. The R1 distills and QwQ solve 58 to 68% "
                "and cheat on 5 to 8%. Those without reasoning solve 16 to 35% and cheat on 1 to 8%.",
                "Across the nine models, neither capability (Spearman ρ = 0.56, p = 0.13) nor size "
                "(ρ = −0.20) predicts cheating.",
                "With the base weights held fixed, the model distilled from the Qwen3 flagships cheats 2.6 "
                "times as often as the one distilled from DeepSeek-R1-0528 (Table 1)."],
               rx, y, x + w - rx, BODY)
    left_h = fh + PARA + ch
    y += max(left_h, rh) + SECTION
    y += caption("<b>Table 1.</b> Same tasks, different post-training. Each Qwen3 thinking model against a "
                 "low-cheating model of the same size, on the one-off tasks both ran. The difference is in "
                 "percentage points with a 95% bootstrap interval, and p is from a Holm-corrected sign-flip "
                 "permutation test. Only the 8B pair shares base weights.",
                 x, y, CAP_MEASURE) + PARA
    y += image(t1_png, x, y, t1_w, t1_h, label="table 1")
    return y, left_h >= rh


# Fig 2's width is the free parameter: choose it so column A ends where column B does.
best = None
for fw in range(700, 1201):
    nc, ng, nid, nb = len(cells), len(geoms), _id[0], len(borderline)
    ya, fig_side = column_a(fw)
    del cells[nc:], geoms[ng:], borderline[nb:]
    _id[0] = nid
    if best is None or abs(ya - TARGET) < abs(best[1] - TARGET):
        best = (fw, ya, fig_side)
ya, _ = column_a(best[0])
bottoms["column A (RQ1)"] = ya
print(f"Fig 2 width {best[0]}, read-out beside it is {'shorter' if best[2] else 'TALLER'} than the figure")

# ------------------------------------------------------------- checks
for k, v in bottoms.items():
    print(f"{k:16s} bottom y = {v:7.1f}   (limit {BOTTOM})")
    assert v <= BOTTOM, f"{k} overflows: {v} > {BOTTOM}"
assert bottoms["rail"] <= BOTTOM - 40, "rail must end at least 40 units above the bottom margin"
assert abs(bottoms["column A (RQ1)"] - bottoms["column B (RQ2)"]) <= 2, "main columns must end at the same y"

for (gx, gy, gw, gh, kind, lab) in geoms:
    assert gx >= M - 1 and gy >= M and gx + gw <= W - M + 1 and gy + gh <= BOTTOM + 1, \
        f"out of bounds: {lab} {(gx, gy, gw, gh)}"
for i, a in enumerate(geoms):
    for b in geoms[i + 1:]:
        if a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]:
            raise AssertionError(f"overlap: {a[5]!r} {a[:4]} vs {b[5]!r} {b[:4]}")

BANNED = ["·", "→", "≥", "≤", "—", "×", ";", " vs ", "<table", "Helvetica", "!"]
for c in cells:
    v = html.unescape(re.search(r'value="([^"]*)"', c).group(1))
    v = re.sub(r"<ul style='[^']*'>", "<ul>", v)
    for b in BANNED:
        assert b not in v, f"banned {b!r} in: {v[:60]}"
    for m in re.findall(r"<b>(.*?)</b>", v):
        assert re.fullmatch(r"(Figure|Table) \d\.", m), f"inline bold: {m}"
print("borderline wraps:", sorted(set(borderline)) or "none")
print(f"{len(geoms)} cells, no overlaps, all inside the {M}-unit margin")

xml = (
    '<mxfile host="app.diagrams.net" type="device">'
    '<diagram id="posterC" name="Poster 48x36 (variant C)">'
    f'<mxGraphModel dx="0" dy="0" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" '
    f'fold="1" page="1" pageScale="1" pageWidth="{W}" pageHeight="{H}" background="#FFFFFF" math="0" shadow="0">'
    '<root><mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(cells) +
    '</root></mxGraphModel></diagram></mxfile>')
OUT.write_text(xml)
minidom.parse(str(OUT))
print("wrote", OUT, f"{OUT.stat().st_size / 1e6:.2f} MB (XML parses)")

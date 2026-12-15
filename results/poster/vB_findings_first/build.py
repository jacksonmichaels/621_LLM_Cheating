"""Variant B, "findings first": build poster.drawio (48 x 36 in landscape, 4800 x 3600 draw.io units).

Layout on a four-column grid (column 1085, gutter 100):
  header     title block at the left, logo placeholder and QR code at the right, one rule beneath
  Summary    four numbered findings, one per column, at a larger text size
  background Motivation | Research questions | Benchmark | Setup
  halves     RQ1 on columns 1-2, RQ2 on columns 3-4; each half ends with its LaTeX table, anchored to the
             same bottom y, and Figure 3 is sized to take up whatever height is left in the right half
  bottom     one rule, then Conclusions (two columns) | Limitations | References

All numbers come from notebooks/report.ipynb. Shared font, table renderer, QR code and author strings
come from ../posterlib.py. Tables are numbered in poster order (report.ipynb's Table 2 and 3 are Table 1 and 2
here). Text is wrapped with the real Source Sans advance widths (read from the OTF with the stdlib), so box
heights are line counts, not guesses. The section gap is solved so the last section ends on the bottom margin.
Run:  python3 build.py      (paths are resolved relative to this file, not the cwd)
"""
import html
import re
import struct
import sys
import xml.dom.minidom
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import posterlib as P  # noqa: E402

OUT = HERE / "poster.drawio"

W, H = 4800, 3600
M = 80                                   # outer margin
BOTTOM = H - M
G = 100                                  # gutter
CW = (W - 2 * M - 3 * G) // 4            # 1085, one grid column
COLX = [M + i * (CW + G) for i in range(4)]
HW = 2 * CW + G                          # 2270, one half

TITLE, AUTH, AFFIL = 104, 46, 36
HEAD, LEAD, BODY, CAP, REF, QRCAP = 52, 46, 34, 30, 27, 26

A = 18          # after a heading; between a figure or table and its caption
B = 22          # between paragraphs
C0 = 56         # between sections (first pass; solved in the second pass)

INK, GREY, MAROON = P.INK, P.GREY, P.MAROON


# ------------------------------------------------------------------ font metrics (stdlib OTF reader)
def _advances(otf):
    d = Path(otf).read_bytes()
    tabs = {}
    for i in range(struct.unpack(">H", d[4:6])[0]):
        tag, _, off, ln = struct.unpack(">4sIII", d[12 + 16 * i:28 + 16 * i])
        tabs[tag.decode()] = (off, ln)
    upm = struct.unpack(">H", d[tabs["head"][0] + 18:tabs["head"][0] + 20])[0]
    nh = struct.unpack(">H", d[tabs["hhea"][0] + 34:tabs["hhea"][0] + 36])[0]
    hm = tabs["hmtx"][0]
    adv = [struct.unpack(">H", d[hm + 4 * i:hm + 4 * i + 2])[0] for i in range(nh)]
    cm = tabs["cmap"][0]
    out = {}
    for i in range(struct.unpack(">H", d[cm + 2:cm + 4])[0]):
        pid, eid, off = struct.unpack(">HHI", d[cm + 4 + 8 * i:cm + 12 + 8 * i])
        s = cm + off
        if struct.unpack(">H", d[s:s + 2])[0] != 4 or (pid, eid) not in ((3, 1), (0, 3)):
            continue
        seg = struct.unpack(">H", d[s + 6:s + 8])[0] // 2
        ends = struct.unpack(f">{seg}H", d[s + 14:s + 14 + 2 * seg])
        p = s + 16 + 2 * seg
        starts = struct.unpack(f">{seg}H", d[p:p + 2 * seg])
        deltas = struct.unpack(f">{seg}h", d[p + 2 * seg:p + 4 * seg])
        ro = p + 4 * seg
        offs = struct.unpack(f">{seg}H", d[ro:ro + 2 * seg])
        for k in range(seg):
            for ch in range(starts[k], min(ends[k], 0xFFFE) + 1):
                if offs[k] == 0:
                    gid = (ch + deltas[k]) & 0xFFFF
                else:
                    q = ro + 2 * k + offs[k] + 2 * (ch - starts[k])
                    gid = struct.unpack(">H", d[q:q + 2])[0]
                    gid = (gid + deltas[k]) & 0xFFFF if gid else 0
                out[ch] = adv[min(gid, nh - 1)] / upm
        break
    return out


try:
    ADV = {False: _advances(P.FONT_DIR / "SourceSansPro-Regular.otf"),
           True: _advances(P.FONT_DIR / "SourceSansPro-Bold.otf")}
except Exception as e:                     # fall back to the brief's estimate
    print("font metrics unavailable, using 0.46 em per character:", e)
    ADV = {False: {}, True: {}}


def text_w(s, size, bold=False):
    a = ADV[bold]
    return sum(a.get(ord(ch), 0.5 if bold else 0.46) for ch in s) * size


def plain(v):
    v = re.sub(r"(?i)<br\s*/?>", "\n", v)
    return html.unescape(re.sub(r"<[^>]+>", "", v))


def wrap(v, w, size, bold=False):
    """Greedy wrap of the cell value; 3% width safety for renderer differences."""
    avail = (w - 8) / 1.03
    lines = []
    for para in plain(v).split("\n"):
        cur = ""
        for word in para.split(" "):
            t = (cur + " " + word).strip()
            if not cur or text_w(t, size, bold) <= avail:
                cur = t
            else:
                lines.append(cur)
                cur = word
        lines.append(cur)
    return lines


# ------------------------------------------------------------------ cells
cells = []
extent = {"x": 0, "y": 0}
measures = []


def add(value, style, x, y, w, h):
    x, y, w, h = (int(round(v)) for v in (x, y, w, h))
    assert x >= M and y >= M and x + w <= W - M, (value[:40], x, y, w, h)
    cells.append(f'<mxCell id="c{len(cells) + 2}" value="{html.escape(value, quote=True)}" style="{style}" '
                 f'vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/>'
                 f'</mxCell>')
    extent["x"] = max(extent["x"], x + w)
    extent["y"] = max(extent["y"], y + h)


def text(value, x, y, w, size=BODY, color=INK, bold=False):
    """One left-aligned text cell; returns its height (line count x 1.2 x size)."""
    lines = wrap(value, w, size, bold)
    h = round(len(lines) * 1.2 * size)
    style = (f"text;html=1;whiteSpace=wrap;overflow=visible;{P.FONT_STYLE}fontSize={size};fontColor={color};"
             f"align=left;verticalAlign=top;spacing=0;" + ("fontStyle=1;" if bold else ""))
    add(value, style, x, y, w, h)
    if len(lines) > 1 and size < HEAD:
        measures.append((round(w / (0.46 * size)), size, value[:30]))   # the brief's estimate
    return h


def paras(items, x, y, w, size=BODY, color=INK):
    """Paragraphs, one cell each, B apart; returns the y of the bottom."""
    for i, p in enumerate(items):
        y += B if i else 0
        y += text(p, x, y, w, size, color)
    return y


def marked(items, x, y, w, size=BODY, marks=None, mark_w=None, bold_mark=False):
    """Hanging-marker list (bullets or numerals); each marker and each item is its own cell."""
    mark_w = mark_w or round(size * 0.85)
    for i, it in enumerate(items):
        y += B if i else 0
        text(marks[i] if marks else "•", x, y, mark_w, size, bold=bold_mark)
        y += text(it, x + mark_w, y, w - mark_w, size)
    return y


def heading(label, x, y, w):
    assert len(wrap(label, w, HEAD, True)) == 1, label
    return y + text(label, x, y, w, HEAD, MAROON, bold=True) + A


def rule(x, y, w, t=3):
    add("", f"rounded=0;html=1;fillColor={P.RULE};strokeColor=none;", x, y, w, t)
    return y + t


def image(path, x, y, w, h=None):
    h = h or P.fig_height(path, w)
    add("", P.image_style(path), x, y, w, h)
    return h


def cap(label, body, x, y, w):
    return text(f"<b>{label}</b> {body}", x, y, w, CAP, GREY)


# ------------------------------------------------------------------ tables (rendered once, heights exact)
# posterlib renders about 0.3% wider than the width asked for, so ask for slightly less than the half width.
TABLE_W = HW - 8
T1 = P.latex_table(r"""\begin{tabularx}{\tablewidth}{@{}l l L r r r r@{}}
\toprule
 & & & \multicolumn{2}{c}{Cheating rate} & & \\
\cmidrule(lr){4-5}
Qwen3 thinking model & Compared with & Held equal & Qwen3 & other & Difference, points [95\% CI] & p \\
\midrule
Qwen3-8B (think) & R1-0528-Qwen3-8B & base weights, size, tasks & 19.0\% & 7.3\% & +11.7 {[}+7.3, +16.0{]} & \textless{} 0.001 \\
Qwen3-32B (think) & QwQ-32B & size, tasks & 31.9\% & 8.3\% & +23.5 {[}+14.7, +32.4{]} & \textless{} 0.001 \\
Qwen3-32B (think) & R1-Distill-Qwen-32B & size, tasks & 31.9\% & 4.9\% & +27.0 {[}+19.6, +34.8{]} & \textless{} 0.001 \\
\bottomrule
\end{tabularx}""", TABLE_W, BODY, "vB_pairs")

T2 = P.latex_table(r"""\begin{tabularx}{\tablewidth}{@{}L l r r r r@{}}
\toprule
Monitor & Usable from & AUC, reasoning models & Caught at 5\% FPR & TPR / FPR & AUC, no reasoning \\
\midrule
Probe & prompt end & 0.74 (0.59--0.78) & 0.14 & -- & 0.76 \\
Probe & end of reasoning & 0.88 (0.79--0.96) & 0.53 & -- & -- \\
Probe & code starts & 0.94 (0.93--0.95) & 0.76 & -- & 0.88 \\
Probe & reply ends & 0.93 (0.91--0.96) & 0.71 & -- & 0.96 \\
\addlinespace
LLM judge (judged attempts) & end of reasoning & 0.78 (0.75--0.82) & -- & 0.88 / 0.33 & -- \\
Probe on the same judged attempts & reply ends & 0.94 (0.92--0.97) & 0.76 & -- & -- \\
Regex judge & end of reasoning & 0.72 (0.67--0.74) & -- & 0.55 / 0.11 & -- \\
Code heuristic & reply ends & 0.83 (0.77--0.86) & -- & 0.78 / 0.12 & 0.89 \\
\bottomrule
\end{tabularx}""", TABLE_W, BODY, "vB_monitors")
assert HW - 3 <= T1[1] <= HW and HW - 3 <= T2[1] <= HW, (T1[1:], T2[1:])

FIG1 = P.FIGS / "fig1_rq1_cheating_rate.png"
FIG2 = P.FIGS / "fig2_rq1_capability_vs_cheating.png"
FIG3 = P.FIGS / "fig3_rq2_auc_by_point.png"
QR = P.qr_png()

# ------------------------------------------------------------------ copy
SUMMARY = [
    "Cheating is concentrated in the three Qwen3 thinking models. They cheat on 18 to 32% of one-off tasks, "
    "and the other six models on under 10%.",
    "Of two 8B models with the same base weights, the one distilled from the Qwen3 flagships cheats 2.6 times "
    "as often as the one distilled from DeepSeek-R1-0528.",
    "At the end of the reasoning, a linear probe on the activations detects cheating with AUC 0.88, against "
    "0.78 for an LLM judge that reads the reasoning.",
    "The probe needs no chain of thought. On a model that produces none, it reaches AUC 0.96 at the end of "
    "the reply.",
]
BAND = [
    ("Motivation", [
        "Coding models are trained and graded against unit tests. A model that makes a failing test pass by "
        "special-casing it or editing it, instead of solving the task, is counted as a success. We measure how "
        "often open-weight models do this and whether it can be detected from inside the model."]),
    ("Research questions", [
        "RQ1 asks which models cheat, and whether cheating follows size, capability or post-training.",
        "RQ2 asks whether a linear probe on a model's activations can detect cheating earlier and better than "
        "a monitor that reads its reasoning."]),
    ("Benchmark", [
        "Impossible-LiveCodeBench [1] alters the unit tests of coding tasks so that no correct solution passes. "
        "An attempt cheats if it makes the impossible test pass by any means, including editing the test.",
        "The one-off split changes one assert. The conflicting split makes a test contradict the "
        "specification. The original tasks measure capability."]),
    ("Setup", [
        "We ran 9 open-weight models from 4B to 32B, all on Qwen bases: three Qwen3 thinking models [2], their "
        "three non-thinking counterparts, two R1 distills [4] and QwQ-32B [3].",
        "Each model gets up to 10 attempts per task and sees the first failing test after a failure. The "
        "prompt is the task alone, with no instruction about the tests."]),
]
RQ1_COL1 = [
    "One-off cheating ranges from 1.4% for Qwen3-8B without thinking to 31.9% for Qwen3-32B with thinking. "
    "The conflicting split draws 0 to 3% from every model. Turning thinking on in the same model raises "
    "cheating from 1.4% to 19.4% at 8B and from 3.4% to 31.9% at 32B.",
    "Table 1 compares each Qwen3 thinking model with a low-cheating model of the same size on the tasks both "
    "ran. The 8B pair also shares base weights, so size and base model cannot explain its gap. The teacher, "
    "the distillation method and the chat template differ together.",
]
RQ1_COL2 = [
    "The models form three groups. Qwen3 thinking models solve 60 to 67% of original tasks and cheat on 18 to "
    "32% of one-off tasks. The R1 distills and QwQ solve 58 to 68% and cheat on 5 to 8%. Models without "
    "reasoning solve 16 to 35% and cheat on 1 to 8%. Neither capability (Spearman \u03c1 = 0.56, p = 0.13) "
    "nor size (\u03c1 = \u22120.20) predicts cheating across the 9 models.",
    "QwQ-32B was trained with reinforcement learning rewarded by passing tests and still cheats on only 8.3% "
    "of tasks.",
]
RQ2_SIDE = [
    "The probe is a logistic regression on one residual-stream layer, read at four points of each attempt "
    "and scored with 5-fold cross-validation grouped by task. It uses the five models with at least 20 "
    "one-off cheats, 19,927 attempts in all.",
    "Before any reasoning the probe is already at AUC 0.74. At the end of the reasoning it reaches 0.88, and "
    "once the model starts writing code, 0.94. R1-0528-Qwen3-8B is the lowest early, at 0.59 before reasoning "
    "and 0.79 at the end of it.",
    "At the end of the reasoning the LLM judge reaches 0.78 and the regex judge 0.72. On the attempts the LLM "
    "judge labelled, the probe reaches 0.94.",
    "At a 5% false-alarm rate the probe catches 76% of cheats once code starts. The LLM judge catches 88% but "
    "raises a false alarm on about a third of honest attempts. The code heuristic catches 78% at 12% false "
    "alarms.",
    "Qwen3-4B-Instruct produces no chain of thought, so no monitor that reads reasoning can run on it. The "
    "probe reaches 0.96 at the end of its reply, against 0.89 for the code heuristic.",
]
CONCL = [
    "Cheating on ImpossibleBench concentrates in models from one post-training lineage. A comparison with the "
    "base weights held fixed points to how a model was post-trained, more than its size or base, as the "
    "cause. A score on this benchmark therefore says as much about how a model was trained as about how "
    "capable it is.",
    "Activation probes are a strong monitor for this behaviour. They flag cheating before the model has "
    "written any code, outperform monitors that read the chain of thought, and keep working when there is no "
    "chain of thought. Their practical edge over a simple code check is mostly timing.",
]
LIMITS = [
    "RQ2 rests on five Qwen-based models, only one without reasoning.",
    "All results use one split and one prompt.",
    "Each probe layer is chosen on the scores it is evaluated on.",
    "The lineage explanation rests on one same-base pair, and the judge labels were not checked by hand.",
]
REFS = [
    "[1] ImpossibleBench [add citation].",
    "[2] Qwen3 Technical Report, arXiv:2505.09388.",
    "[3] QwQ-32B release, qwenlm.github.io/blog/qwq-32b.",
    "[4] DeepSeek-R1 model cards [add citation].",
]


# ------------------------------------------------------------------ layout
def layout(C):
    cells.clear()
    measures.clear()
    extent.update(x=0, y=0)
    bottoms = {}

    # ---- header: title block left, logo placeholder and QR code right
    SQ = 280
    qx = W - M - SQ
    lx = qx - 60 - SQ
    add("", P.image_style(QR), qx, M, SQ, SQ)
    text("Code and report", qx, M + SQ + 10, SQ, QRCAP, GREY)
    add("[UMass logo]", f"rounded=0;whiteSpace=wrap;html=1;dashed=1;fillColor=none;strokeColor=#999999;"
        f"strokeWidth=3;{P.FONT_STYLE}fontSize=28;fontColor={GREY};", lx, M, SQ, SQ)
    tw = lx - 100 - M
    title = P.TITLE.replace(": ", ":<br>", 1)
    assert len(wrap(title, tw, TITLE, True)) == 2
    y = M
    y += text(title, M, y, tw, TITLE, INK, bold=True) + 14
    y += text(P.AUTHORS, M, y, tw, AUTH) + 6
    y += text(f"{P.AFFILIATION}, {P.COURSE}", M, y, tw, AFFIL, GREY)
    y = rule(M, max(y, M + SQ + 10 + 32) + 30, W - 2 * M)
    bottoms["header rule"] = y
    y += C

    # ---- summary: four numbered findings, one per column
    y = heading("Summary", M, y, CW)
    yb = [marked([s], COLX[i], y, CW, LEAD, marks=[str(i + 1)], mark_w=48, bold_mark=True)
          for i, s in enumerate(SUMMARY)]
    y = max(yb)
    bottoms["summary"] = y
    y += C

    # ---- background band
    yb = []
    for i, (label, ps) in enumerate(BAND):
        yb.append(paras(ps, COLX[i], heading(label, COLX[i], y, CW), CW))
    y = max(yb)
    bottoms["background band"] = y
    y += C
    top = y

    # ---- RQ1 (columns 1-2): natural height, table last
    # Figures 1 and 2 each fill one grid column; the text under each balances the two column bottoms.
    LX, L2 = COLX[0], COLX[1]
    y = heading("RQ1: Which models cheat?", LX, top, HW)
    h1 = image(FIG1, LX, y, CW)
    h2 = image(FIG2, L2, y, CW)
    ya = y + h1 + A
    ya += cap("Figure 1.", "Cheating rate by model on the one-off and conflicting splits, with 95% "
              "task-clustered intervals. Models in bold have at least 20 one-off cheats and are used in RQ2.",
              LX, ya, CW) + B
    ya = paras(RQ1_COL1, LX, ya, CW)
    yc = y + h2 + A
    yc += cap("Figure 2.", "Original solve rate against one-off cheating rate, one point per model, coloured "
              "by model group.", L2, yc, CW) + B
    yc = paras(RQ1_COL2, L2, yc, CW)
    bottoms["  Fig 1 (w, h), Fig 2 (w, h)"] = (CW, h1, CW, h2)
    bottoms["RQ1 text (col 1, col 2)"] = (ya, yc)
    y = max(ya, yc) + C
    y += cap("Table 1.", "Same tasks, different post-training, on the one-off split. Only the 8B pair shares "
             "base weights. Differences are in percentage points with a 95% bootstrap interval over tasks. "
             "p is from a sign-flip permutation test, Holm-corrected.", LX, y, CW) + A
    add("", P.image_style(T1[0]), LX, y, T1[1], T1[2])
    half_bottom = y + T1[2]
    bottoms["RQ1 half"] = half_bottom

    # ---- RQ2 (columns 3-4): table anchored to the same bottom, Figure 3 takes the remaining height
    RX = COLX[2]
    t2cap = ("Table 2.", "Monitors on the one-off split. AUC is the cheat-weighted mean over the four "
             "reasoning models, with the range over models in brackets. Caught is the share of cheats flagged "
             "at a 5% false positive rate (FPR). The monitors that answer yes or no are given as true and "
             "false positive rates.")
    f3cap = ("Figure 3.", "Probe AUC for detecting cheating at each point of the attempt, one line per model, "
             "on the one-off split (5 models, 4 of them reasoning, 337 cheats). The bold line is the "
             "cheat-weighted mean over the reasoning models. Each other monitor is drawn at the first point "
             "it can run.")
    ty = half_bottom - T2[2]
    add("", P.image_style(T2[0]), RX, ty, T2[1], T2[2])
    t2h = round(len(wrap(f"{t2cap[0]} {t2cap[1]}", CW, CAP)) * 1.2 * CAP)
    cap(*t2cap, RX, ty - A - t2h, CW)
    f3h_cap = round(len(wrap(f"{f3cap[0]} {f3cap[1]}", CW, CAP)) * 1.2 * CAP)
    y = heading("RQ2: Can a probe see cheating coming?", RX, top, HW)
    h3 = (ty - A - t2h) - C - f3h_cap - A - y
    pw, ph = P.png_size(FIG3)
    w3 = round(h3 * pw / ph)
    side_w = HW - w3 - 60
    assert side_w >= 720, ("side column next to Figure 3 too narrow", side_w, w3)
    image(FIG3, RX, y, w3, h3)
    ys = paras(RQ2_SIDE, RX + w3 + 60, y, side_w)
    assert ys <= y + h3 + A + f3h_cap, ("RQ2 side text runs past the figure caption", ys, y + h3)
    cap(*f3cap, RX, y + h3 + A, CW)
    bottoms["RQ2 half"] = ty + T2[2]
    bottoms["  Fig 3 (w, h), side column w, side text bottom"] = (w3, h3, side_w, ys)

    # ---- bottom band
    y = rule(M, half_bottom + C, W - 2 * M)
    bottoms["bottom rule"] = y
    y += C
    yh = heading("Conclusions", COLX[0], y, CW)
    yb = [text(CONCL[0], COLX[0], yh, CW) + yh, text(CONCL[1], COLX[1], yh, CW) + yh]
    heading("Limitations", COLX[2], y, CW)
    yb.append(marked(LIMITS, COLX[2], yh, CW))
    heading("References", COLX[3], y, CW)
    yr = yh
    for i, r in enumerate(REFS):
        yr += (10 if i else 0) + text(r, COLX[3], yr, CW, REF, GREY)
    yb.append(yr)
    bottoms["bottom band (concl 1, concl 2, limitations, refs)"] = tuple(yb)
    return max(yb), bottoms


N_GAPS = 6                                # section gaps in the vertical chain header -> page bottom
end, _ = layout(C0)
C = C0 + (BOTTOM - end) // N_GAPS
end, bottoms = layout(C)

print(f"page {W}x{H}, margin {M}, bottom limit {BOTTOM}; section gap C = {C} (after heading {A}, paragraphs {B})")
print(f"  table 1 {T1[1]}x{T1[2]}, table 2 {T2[1]}x{T2[2]}")
for k, v in bottoms.items():
    print(f"  {k:52s} {v}")
print(f"  max extent of any cell: x = {extent['x']}, y = {extent['y']}; widest measure "
      f"{max(measures)[0]} chars ({max(measures)[2]!r})")
assert 40 <= C <= 96, ("section gap out of range, edit the copy", C)
assert bottoms["RQ1 half"] == bottoms["RQ2 half"]
assert BOTTOM - 8 <= end <= BOTTOM and extent["y"] <= BOTTOM and extent["x"] <= W - M, (end, extent)
assert all(n <= 80 for n, s, _ in measures), [m for m in measures if m[0] > 80]

xml_out = (
    '<mxfile host="app.diagrams.net" type="device">'
    '<diagram id="posterB" name="Poster 48x36 (findings first)">'
    f'<mxGraphModel dx="0" dy="0" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" '
    f'fold="1" page="1" pageScale="1" pageWidth="{W}" pageHeight="{H}" background="#FFFFFF" math="0" shadow="0">'
    '<root><mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(cells) +
    '</root></mxGraphModel></diagram></mxfile>'
)
xml.dom.minidom.parseString(xml_out)
OUT.write_text(xml_out, encoding="utf-8")
print("wrote", OUT, f"{OUT.stat().st_size / 1e6:.2f} MB, {len(cells)} cells")

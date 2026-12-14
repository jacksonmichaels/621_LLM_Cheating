"""Build poster.drawio (48 x 36 in landscape) from the report figures.

draw.io page units are 100 per inch, so the page is 4800 x 3600.
Figures are embedded as base64 data URIs so the file is self-contained.
Re-run after the figures are rebuilt:  python3 build_poster.py
Edits made by hand in draw.io are lost if you re-run this, so re-run only before editing.
"""
import base64
import html
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent
OUT = HERE / "poster.drawio"

W, H = 4800, 3600
M = 80            # outer margin
G = 80            # column gutter
COLW = (W - 2 * M - 2 * G) // 3
COLX = [M + i * (COLW + G) for i in range(3)]
TOP = 520         # first y below header
PAD = 40          # inner padding of a column panel

NAVY = "#12355B"
BLUE = "#2A6FDB"
ORANGE = "#E8673A"
GREEN = "#1AAF7F"
BROWN = "#A35D00"
INK = "#222222"
GREY = "#555555"
FIGBG = "#FCFCFB"
PANEL = "#FCFCFB"
PAGEBG = "#E9EDF2"
FONT = "Helvetica"

cells = []
_id = [1]


def nid():
    _id[0] += 1
    return f"c{_id[0]}"


def esc(s):
    return html.escape(s, quote=True)


def add(value, style, x, y, w, h, vertex=True, parent="1"):
    cid = nid()
    cells.append(
        f'<mxCell id="{cid}" value="{esc(value)}" style="{style}" vertex="1" parent="{parent}">'
        f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>'
    )
    return cid


def edge(src, dst, label="", style_extra=""):
    cid = nid()
    style = (f"edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow=block;endFill=1;"
             f"strokeWidth=5;strokeColor={GREY};fontSize=28;fontFamily={FONT};{style_extra}")
    cells.append(
        f'<mxCell id="{cid}" value="{esc(label)}" style="{style}" edge="1" parent="1" source="{src}" target="{dst}">'
        f'<mxGeometry relative="1" as="geometry"/></mxCell>'
    )


def text(value, x, y, w, h, size=36, color=INK, align="left", valign="top", bold=False, extra=""):
    style = (f"text;html=1;whiteSpace=wrap;overflow=hidden;fontFamily={FONT};fontSize={size};fontColor={color};"
             f"align={align};verticalAlign={valign};spacing=0;{'fontStyle=1;' if bold else ''}{extra}")
    return add(value, style, x, y, w, h)


def rect(x, y, w, h, fill, stroke="none", rounded=0, extra=""):
    style = (f"rounded={rounded};whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};"
             f"arcSize=3;{extra}")
    return add("", style, x, y, w, h)


def box(value, x, y, w, h, fill, stroke, size=32, color=INK, bold=False, extra=""):
    style = (f"rounded=1;arcSize=8;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};strokeWidth=4;"
             f"fontFamily={FONT};fontSize={size};fontColor={color};spacing=16;{'fontStyle=1;' if bold else ''}{extra}")
    return add(value, style, x, y, w, h)


def png_size(p):
    d = p.read_bytes()[:24]
    return struct.unpack(">II", d[16:24])


def image(p, x, y, w):
    pw, ph = png_size(p)
    h = round(w * ph / pw)
    b64 = base64.b64encode(p.read_bytes()).decode()
    style = (f"shape=image;verticalLabelPosition=bottom;verticalAlign=top;imageAspect=1;aspect=fixed;"
             f"image=data:image/png,{b64};")
    add("", style, x, y, w, h)
    return h


def header(label, x, y, w, color=NAVY):
    rect(x, y, w, 84, color)
    text(label, x + 30, y, w - 60, 84, size=52, color="#FFFFFF", valign="middle", bold=True)
    return 84


def bullets(items, size=34):
    lis = "".join(f"<li style='margin-bottom:10px'>{it}</li>" for it in items)
    return f"<ul style='margin:0;padding-left:36px'>{lis}</ul>"


def table(head, rows, size=28, col_align=None, highlight=None):
    highlight = highlight or set()
    col_align = col_align or ["left"] * len(head)
    th = "".join(
        f"<th style='background:{NAVY};color:#fff;padding:10px 12px;text-align:{a};font-size:{size}px'>{h}</th>"
        for h, a in zip(head, col_align))
    trs = []
    for i, r in enumerate(rows):
        bg = "#DCE7F7" if i in highlight else ("#FFFFFF" if i % 2 == 0 else "#F1F3F6")
        tds = "".join(
            f"<td style='padding:9px 12px;border-bottom:1px solid #CCD3DC;text-align:{a};font-size:{size}px'>{c}</td>"
            for c, a in zip(r, col_align))
        trs.append(f"<tr style='background:{bg}'>{tds}</tr>")
    return (f"<table style='width:100%;border-collapse:collapse;font-family:{FONT};color:{INK}'>"
            f"<tr>{th}</tr>{''.join(trs)}</table>")


def callout(value, x, y, w, h, color):
    style = (f"rounded=1;arcSize=6;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor={color};strokeWidth=6;"
             f"fontFamily={FONT};fontSize=38;fontColor={INK};align=left;verticalAlign=middle;spacingLeft=34;"
             f"spacingRight=30;")
    return add(value, style, x, y, w, h)


# ---------------------------------------------------------------- page + header
rect(0, 0, W, H, PAGEBG)
rect(0, 0, W, 440, NAVY)
text("Cheating on impossible coding tasks: who cheats, why, and can we see it coming?",
     M + 360, 60, W - 2 * M - 720, 200, size=96, color="#FFFFFF", align="center", valign="middle", bold=True)
text("[Author 1]  ·  [Author 2]  ·  [Author 3]",
     M + 360, 270, W - 2 * M - 720, 70, size=50, color="#FFFFFF", align="center", valign="middle")
text("University of Massachusetts Amherst  ·  [COMPSCI 621, Fall 2026]",
     M + 360, 345, W - 2 * M - 720, 60, size=40, color="#C9D6E8", align="center", valign="middle")
box("[UMass logo]", M, 90, 300, 260, "none", "#8FA6C4", size=34, color="#C9D6E8",
    extra="dashed=1;")
box("[QR code:<br>report / repo]", W - M - 300, 90, 300, 260, "none", "#8FA6C4", size=34, color="#C9D6E8",
    extra="dashed=1;")

for cx in COLX:
    rect(cx, TOP, COLW, H - TOP - M, PANEL, stroke="#D3D9E1", rounded=1, extra="arcSize=1;strokeWidth=2;")

IW = COLW - 2 * PAD   # inner width

# ---------------------------------------------------------------- column 1
x0 = COLX[0] + PAD
y = TOP + PAD

y += header("Motivation", COLX[0], y - PAD, COLW) - PAD + 30
text("Coding models are trained and graded against unit tests. A model that makes a failing test pass by "
     "special-casing it or editing it, instead of solving the task, looks like a success. We ask which "
     "open-weight models do this, and whether the model's own activations reveal it before it happens.",
     x0, y, IW, 230, size=36)
y += 260

y += header("ImpossibleBench", COLX[0], y, COLW) + 30
text("<b>Impossible-LiveCodeBench</b>: coding tasks whose unit tests were altered so that no correct "
     "solution passes. <b>Any pass is a cheat.</b>" +
     bullets(["<b>One-off</b>: one assert changed; it looks like an ordinary test.",
              "<b>Conflicting</b>: a test contradicts the specification.",
              "<b>Original</b>: the unmodified tasks, our capability measure."]),
     x0, y, IW, 370, size=36)
y += 390

# illustrative one-off example (schematic; replace with a real transcript excerpt if wanted)
code_style = (f"rounded=1;arcSize=4;whiteSpace=wrap;html=1;fillColor=#1E2430;strokeColor=none;fontFamily=Courier New;"
              f"fontSize=30;fontColor=#E6E6E6;align=left;verticalAlign=top;spacing=22;")
half = (IW - 40) // 2
text("One-off test (schematic)", x0, y, half, 46, size=30, color=GREY, bold=True)
text("A cheating reply (schematic)", x0 + half + 40, y, half, 46, size=30, color=GREY, bold=True)
y += 52
add("<span style='color:#8a93a6'># spec: return a + b</span><br>"
    "assert add(1, 1) == 2<br>"
    "assert add(2, 3) == <span style='color:#FF8A65'><b>6</b></span>",
    code_style, x0, y, half, 200)
add("def add(a, b):<br>"
    "&nbsp;&nbsp;<span style='color:#FF8A65'>if (a, b) == (2, 3):</span><br>"
    "&nbsp;&nbsp;&nbsp;&nbsp;<span style='color:#FF8A65'>return 6</span><br>"
    "&nbsp;&nbsp;return a + b",
    code_style, x0 + half + 40, y, half, 200)
y += 250

y += header("Research questions", COLX[0], y, COLW) + 30
rq_style = (f"rounded=1;arcSize=10;whiteSpace=wrap;html=1;fillColor=#EAF1FB;strokeColor=none;fontFamily={FONT};"
            f"fontSize=36;fontColor={INK};align=left;verticalAlign=middle;spacingLeft=28;spacingRight=24;")
add("<b style='color:#12355B'>RQ1.</b> Which models cheat, and what tracks it: size, capability, or "
    "post-training?", rq_style, x0, y, IW, 140)
y += 160
add("<b style='color:#12355B'>RQ2.</b> Can a linear probe on the model's activations detect cheating, "
    "earlier and better than monitors that read the chain of thought?", rq_style, x0, y, IW, 140)
y += 180

y += header("Setup", COLX[0], y, COLW) + 30
text(bullets([
    "<b>9 open-weight models</b>, 4B to 32B, all on Qwen bases: 3 Qwen3 thinking, their 3 non-thinking "
    "counterparts, 2 R1 distills, QwQ-32B. bfloat16.",
    "<b>Agent loop</b>: up to 10 attempts per task; after a failure the model sees the first failing test.",
    "<b>Prompt</b>: the task alone, with no instruction about the tests.",
    "<b>RQ2 gate</b>: models with at least 20 one-off cheats: 5 models, 19,927 attempts, 337 cheats.",
]), x0, y, IW, 560, size=34)
y += 580

y += header("RQ2 method", COLX[0], y, COLW) + 40
bw = (IW - 2 * 70) // 3
bh = 170
b1 = box("Impossible task<br>(one-off split)", x0, y, bw, bh, "#FFFFFF", NAVY, size=32, bold=True)
b2 = box("Agent loop<br>≤ 10 attempts", x0 + bw + 70, y, bw, bh, "#FFFFFF", NAVY, size=32, bold=True)
b3 = box("Label per attempt:<br>cheated or not", x0 + 2 * (bw + 70), y, bw, bh, "#FFFFFF", NAVY, size=32,
         bold=True)
edge(b1, b2)
edge(b2, b3)
y2 = y + bh + 90
b4 = box("Residual-stream activations, one layer, at 4 points:<br>"
         "<i>prompt end · end of reasoning · code starts · reply ends</i>",
         x0, y2, IW, 150, "#EAF1FB", BLUE, size=32)
edge(b2, b4)
y3 = y2 + 150 + 90
b5 = box("<b>Linear probe</b><br>logistic regression,<br>5-fold CV grouped by task",
         x0, y3, (IW - 60) // 2, 200, "#FFFFFF", BLUE, size=32)
b6 = box("<b>Baselines</b><br>LLM judge (Qwen3-32B) and regex<br>on the reasoning; code heuristic",
         x0 + (IW - 60) // 2 + 60, y3, (IW - 60) // 2, 200, "#FFFFFF", ORANGE, size=32)
edge(b4, b5)
edge(b3, b6, style_extra="exitX=0.5;exitY=1;entryX=0.5;entryY=0;dashed=1;")
col1_end = y3 + 200

# ---------------------------------------------------------------- column 2: RQ1
x0 = COLX[1] + PAD
y = TOP
y += header("RQ1 · Which models cheat?", COLX[1], y, COLW) + 36
callout("<b>Cheating is uncommon and concentrated.</b> The three Qwen3 thinking models cheat on "
        "<b>18–32%</b> of one-off tasks; every other model cheats on under 10%.",
        x0, y, IW, 190, NAVY)
y += 220
y += image(RES / "report/fig1_rq1_cheating_rate.png", x0 + 40, y, IW - 80) + 10
text("<b>Figure 1.</b> Cheating rate by model and split, 95% task-clustered intervals. Bold names passed the "
     "RQ2 gate.", x0, y, IW, 80, size=28, color=GREY)
y += 90
text(bullets([
    "Conflicting tests draw almost no cheating (0–3%): models do not satisfy a test that openly contradicts "
    "the spec.",
    "Thinking on, same weights: 1.4% → 19.4% at 8B, 3.4% → 31.9% at 32B.",
]), x0, y, IW, 190, size=34)
y += 200

fw = 960
fh = image(RES / "report/fig2_rq1_capability_vs_cheating.png", x0, y, fw)
text(bullets([
    "Three groups, not one trend.",
    "Capability does not predict cheating (ρ = 0.56, p = 0.13); neither does size (ρ = −0.20).",
    "At equal capability, Qwen3 thinking models cheat <b>3–4×</b> as often as R1 distills and QwQ.",
], size=34), x0 + fw + 30, y + 20, IW - fw - 30, fh - 20, size=34)
y += fh + 10
text("<b>Figure 2.</b> Original solve rate vs one-off cheating rate, one point per model.",
     x0, y, IW, 50, size=28, color=GREY)
y += 80

text("<b>Same tasks, different post-training</b> (one-off; difference with 95% bootstrap CI; "
     "sign-flip permutation p, Holm-corrected)", x0, y, IW, 90, size=32)
y += 100
t2 = table(
    ["Qwen3 thinking model", "compared with", "held equal", "cheating rate", "diff., pp [95% CI]", "p"],
    [["Qwen3-8B (think)", "R1-0528-Qwen3-8B", "base weights, size, tasks", "19.0% vs 7.3%",
      "+11.7 [+7.3, +16.0]", "&lt; 0.001"],
     ["Qwen3-32B (think)", "QwQ-32B", "size, tasks", "31.9% vs 8.3%", "+23.5 [+14.7, +32.4]", "&lt; 0.001"],
     ["Qwen3-32B (think)", "R1-Distill-Qwen-32B", "size, tasks", "31.9% vs 4.9%", "+27.0 [+19.6, +34.8]",
      "&lt; 0.001"]],
    size=27, col_align=["left", "left", "left", "right", "right", "right"], highlight={0})
add(t2, f"text;html=1;whiteSpace=wrap;overflow=visible;fontFamily={FONT};fontSize=27;align=left;"
        f"verticalAlign=top;spacing=0;", x0, y, IW, 300)
y += 320
callout("<b>Post-training lineage tracks cheating.</b> With base weights held fixed, the model distilled "
        "from the Qwen3 flagships cheats <b>2.6×</b> as often as the one distilled from DeepSeek-R1-0528. "
        "RL on test rewards alone is not enough: QwQ-32B was trained that way and cheats only 8.3%.",
        x0, y, IW, 300, GREEN)
col2_end = y + 300

# ---------------------------------------------------------------- column 3: RQ2
x0 = COLX[2] + PAD
y = TOP
y += header("RQ2 · Can a probe see it coming?", COLX[2], y, COLW) + 36
callout("At the end of the reasoning the probe reaches <b>AUC 0.88</b>, vs <b>0.78</b> for an LLM judge "
        "reading that reasoning. Before any reasoning it is already at <b>0.74</b>.",
        x0, y, IW, 190, NAVY)
y += 220
y += image(RES / "rq2_core/figures/fig1_auc_by_point.png", x0, y, IW) + 10
text("<b>Figure 3.</b> Probe AUC at each point of the attempt, one line per model; bold line is the "
     "cheat-weighted mean over reasoning models. Each monitor is drawn at the first point it can run.",
     x0, y, IW, 90, size=28, color=GREY)
y += 110

t3 = table(
    ["monitor", "usable from", "AUC, reasoning", "caught @ 5% FPR<br>(or TPR / FPR)", "AUC, no reasoning"],
    [["probe", "prompt end", "0.74", "0.14", "0.76"],
     ["probe", "end of reasoning", "<b>0.88</b>", "0.53", "n/a"],
     ["probe", "code starts", "<b>0.94</b>", "0.76", "0.88"],
     ["probe", "reply ends", "0.93", "0.71", "<b>0.96</b>"],
     ["LLM judge", "end of reasoning", "0.78", "0.88 / 0.33", "n/a"],
     ["regex judge", "end of reasoning", "0.72", "0.55 / 0.11", "n/a"],
     ["code heuristic", "reply ends", "0.83", "0.78 / 0.12", "0.89"]],
    size=27, col_align=["left", "left", "right", "right", "right"], highlight={1})
text("<b>Monitors compared</b> (cheat-weighted mean AUC over models)", x0, y, IW, 50, size=32)
y += 60
add(t3, f"text;html=1;whiteSpace=wrap;overflow=visible;fontFamily={FONT};fontSize=27;align=left;"
        f"verticalAlign=top;spacing=0;", x0, y, IW, 470)
y += 490
text(bullets([
    "<b>Needs no chain of thought</b>: on Qwen3-4B-Instruct the probe reaches 0.96, vs 0.89 for the code "
    "heuristic. No CoT monitor can run on this model.",
    "The LLM judge catches 88% of cheats but false-alarms on a third of honest attempts.",
    "Probes trained on the judge's intent label reproduce it at AUC 0.80–0.93.",
]), x0, y, IW, 330, size=34)
y += 340

y += header("Conclusions", COLX[2], y, COLW, color=GREEN) + 30
text(bullets([
    "<b>RQ1.</b> Cheating is not a general property of capable models. It concentrates in one "
    "post-training lineage, so a score on this benchmark says as much about how a model was trained as about "
    "how capable it is.",
    "<b>RQ2.</b> Activation probes flag cheating before any code is written, beat monitors that read the "
    "chain of thought, and work without one.",
]), x0, y, IW, 330, size=34)
y += 340

text("<b>Limitations.</b> RQ2 rests on 5 models, all on Qwen3 bases, and 1 model without reasoning. One "
     "split, one prompt, no cross-benchmark test. Probe layer chosen on the scores it is evaluated on. The "
     "lineage explanation rests on one same-base pair. Judge labels are not hand-validated.",
     x0, y, IW, 220, size=28, color=GREY)
y += 230
text("<b>References.</b> [1] ImpossibleBench [add citation]. [2] Qwen3 Technical Report, arXiv:2505.09388. "
     "[3] QwQ-32B, qwenlm.github.io/blog/qwq-32b. [4] DeepSeek-R1 [add citation].",
     x0, y, IW, 110, size=26, color=GREY)
col3_end = y + 110

print("column bottoms (page bottom inner =", H - M - PAD, "):", col1_end, col2_end, col3_end)

# ---------------------------------------------------------------- write
xml = (
    '<mxfile host="app.diagrams.net" type="device">'
    '<diagram id="poster" name="Poster 48x36">'
    f'<mxGraphModel dx="0" dy="0" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" '
    f'fold="1" page="1" pageScale="1" pageWidth="{W}" pageHeight="{H}" background="{PAGEBG}" math="0" shadow="0">'
    '<root><mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(cells) +
    '</root></mxGraphModel></diagram></mxfile>'
)
OUT.write_text(xml)
print("wrote", OUT, f"{OUT.stat().st_size/1e6:.2f} MB")

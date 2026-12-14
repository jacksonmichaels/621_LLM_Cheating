"""Rough PNG preview of a poster.drawio (NOT draw.io's renderer: text wrapping and HTML tables are approximate).

Draws embedded images, shape outlines/fills and edges, and word-wrapped text with tags stripped.
Red boxes mark text whose wrapped height overflows its cell. Usage (abr_env, has PIL):
    python preview.py vA_minimal_columns/poster.drawio [scale]
"""
import base64
import html
import io
import re
import sys
import xml.dom.minidom as md
from pathlib import Path

import matplotlib
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import posterlib
FONTDIR = posterlib.FONT_DIR
path = Path(sys.argv[1])
SC = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25

doc = md.parse(str(path))
g = doc.getElementsByTagName("mxGraphModel")[0]
W, H = int(g.getAttribute("pageWidth")), int(g.getAttribute("pageHeight"))
img = Image.new("RGB", (int(W * SC), int(H * SC)), g.getAttribute("background") or "#FFFFFF")
dr = ImageDraw.Draw(img)
fonts = {}


def font(px, bold):
    key = (max(6, round(px * SC)), bold)
    if key not in fonts:
        fonts[key] = ImageFont.truetype(str(FONTDIR / ("SourceSansPro-Bold.otf" if bold else "SourceSansPro-Regular.otf")), key[0])
    return fonts[key]


def style_of(s):
    return dict(kv.split("=", 1) for kv in s.split(";") if "=" in kv)


def plain(v):
    v = re.sub(r"(?i)<br\s*/?>|</tr>|</p>|</div>", "\n", v)
    v = re.sub(r"(?i)<li[^>]*>", "\n• ", v)
    v = re.sub(r"(?i)</t[dh]>", "   ", v)
    v = re.sub(r"<[^>]+>", "", v)
    return html.unescape(v).replace("\xa0", " ")


def wrap(text, f, width):
    lines = []
    for para in text.split("\n"):
        if not para.strip():
            continue
        cur = ""
        for word in para.split(" "):
            t = (cur + " " + word).strip()
            if dr.textlength(t, font=f) <= width or not cur:
                cur = t
            else:
                lines.append(cur)
                cur = word
        lines.append(cur)
    return lines


cells = {c.getAttribute("id"): c for c in doc.getElementsByTagName("mxCell")}
geo = {}
overflow = 0
for c in cells.values():
    gs = c.getElementsByTagName("mxGeometry")
    if c.getAttribute("vertex") != "1" or not gs:
        continue
    gg = gs[0]
    x, y, w, h = (float(gg.getAttribute(a) or 0) for a in ("x", "y", "width", "height"))
    geo[c.getAttribute("id")] = (x, y, w, h)
    st = style_of(c.getAttribute("style"))
    box = [x * SC, y * SC, (x + w) * SC, (y + h) * SC]
    if "image" in st and st["image"].startswith("data:image/png,"):
        im = Image.open(io.BytesIO(base64.b64decode(st["image"].split(",", 1)[1]))).convert("RGB")
        img.paste(im.resize((max(1, int(w * SC)), max(1, int(h * SC)))), (int(x * SC), int(y * SC)))
        continue
    fill, stroke = st.get("fillColor", "none"), st.get("strokeColor", "#000000")
    if not c.getAttribute("style").startswith("text") and (fill != "none" or stroke != "none"):
        dr.rectangle(box, fill=None if fill in ("none", "") else fill,
                     outline=None if stroke in ("none", "") else stroke,
                     width=max(1, round(float(st.get("strokeWidth", 1)) * SC)))
    val = c.getAttribute("value")
    if not val:
        continue
    size = float(st.get("fontSize", 12))
    bold = st.get("fontStyle", "0") in ("1", "3")
    f = font(size, bold)
    pad = float(st.get("spacing", 2)) + 4
    lines = wrap(plain(val), f, max(10, (w - 2 * pad) * SC))
    m_lh = re.search(r"line-height:\s*([\d.]+)", val)
    lh = size * (float(m_lh.group(1)) if m_lh else 1.2) * SC
    th = lh * len(lines)
    va = st.get("verticalAlign", "middle")
    ty = box[1] + pad * SC if va == "top" else box[1] + (h * SC - th) / 2 if va == "middle" else box[3] - th
    for i, ln in enumerate(lines):
        tw = dr.textlength(ln, font=f)
        al = st.get("align", "center")
        tx = box[0] + pad * SC if al == "left" else box[2] - tw - pad * SC if al == "right" else (box[0] + box[2] - tw) / 2
        dr.text((tx, ty + i * lh), ln, fill=st.get("fontColor", "#000000"), font=f)
    if th > h * SC + 2:
        overflow += 1
        dr.rectangle(box, outline="red", width=2)

for c in cells.values():
    if c.getAttribute("edge") == "1" and c.getAttribute("source") in geo and c.getAttribute("target") in geo:
        (x1, y1, w1, h1), (x2, y2, w2, h2) = geo[c.getAttribute("source")], geo[c.getAttribute("target")]
        dr.line([((x1 + w1 / 2) * SC, (y1 + h1 / 2) * SC), ((x2 + w2 / 2) * SC, (y2 + h2 / 2) * SC)],
                fill="#999999", width=1)

out = path.with_name("preview.png")
img.save(out)
print(f"{out}  {img.size}  text cells overflowing (red): {overflow}")

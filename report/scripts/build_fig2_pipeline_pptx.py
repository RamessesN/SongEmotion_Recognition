#!/usr/bin/env python3
# This code was made with the help of Generative AI.
"""Build Fig. 2 (pipeline overview) as an editable PowerPoint slide.

GenAI note (coursework section 8): this script was generated with Claude Code
(Anthropic). Prompt, in full: "改好后的pipeline图在哪？我想要类似sgfnet那种图文并茂的，
而不是纯文字" (after asking for a PowerPoint design of Fig. 2 in the style of
Fig. 1/2 of the SGFNet paper). The group reviews and edits the output.

Output: report/figures/fig2_pipeline_v2.pptx (one 18 x 5.6 cm slide, so the
font sizes set here are the printed sizes at 0.97\\textwidth). Export it to PDF
from PowerPoint (File > Export > PDF) as report/figures/fig2_pipeline_v2.pdf.

Thumbnails are cropped from committed repository figures; the 4 x 4 matrix
uses the row proportions of the CNN [A4; unweighted] test confusion matrix
shown in fig4_confusion_matrices.pdf. Run: python3 report/scripts/build_fig2_pipeline_pptx.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Cm, Pt
from lxml import etree

REPO = Path(__file__).resolve().parents[2]
FIG = REPO / "report" / "figures"
TMP = Path(tempfile.mkdtemp(prefix="fig2_assets_"))  # crops are embedded in the .pptx
DOC = REPO / "documentation"

FONT = "Calibri"

# draw.io-style palette: (fill, border)
YELLOW = ("FFF2CC", "D6B656")   # preprocessing / train-only fitting
BLUE = ("DAE8FC", "6C8EBF")     # models
GREEN = ("D5E8D4", "82B366")    # augmentation / validation selection
GREY = ("F5F5F5", "666666")     # references, protocol
RED = "B85450"
BLACK = "000000"


def rgb(h: str) -> RGBColor:
    return RGBColor.from_string(h)


# ---------------------------------------------------------------- thumbnails
def crop(src: Path, box: tuple[int, int, int, int], out: str) -> Path:
    p = TMP / out
    Image.open(src).convert("RGB").crop(box).save(p)
    return p


WAVE = crop(DOC / "R2-Data_Analysis_and_Exploration/r2_audio_quality/results/representative_waveforms.png",
            (165, 372, 1560, 572), "wave_q2.png")
WAVE3 = crop(DOC / "R2-Data_Analysis_and_Exploration/r2_audio_quality/results/representative_waveforms.png",
             (165, 642, 1560, 840), "wave_q3.png")
LOGMEL = crop(DOC / "R2-Data_Analysis_and_Exploration/r2_logmel_pca/results/logmel/representative_logmel.png",
              (120, 731, 988, 1274), "logmel_q3.png")

# CNN [A4; unweighted] test confusion matrix, row proportions (Fig. 4a)
CM = [[0.669, 0.095, 0.075, 0.160],
      [0.075, 0.881, 0.029, 0.015],
      [0.041, 0.016, 0.472, 0.472],
      [0.082, 0.010, 0.264, 0.645]]

prs = Presentation()
prs.slide_width, prs.slide_height = Cm(18), Cm(5.6)
slide = prs.slides.add_slide(prs.slide_layouts[6])
S = slide.shapes


# ---------------------------------------------------------------- helpers
def style_line(shape, color=BLACK, width=0.75, dash=None):
    ln = shape.line
    ln.color.rgb = rgb(color)
    ln.width = Pt(width)
    if dash:
        ln.dash_style = dash


def set_text(shape, lines, size=6.5, bold=True, italic=True, color=BLACK,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, vert=None):
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, Cm(0.03))
    if vert:
        tf._txBody.find(qn("a:bodyPr")).set("vert", vert)
    if isinstance(lines, str):
        lines = [lines]
    for i, item in enumerate(lines):
        if isinstance(item, str):
            item = (item, {})
        text, opt = item
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = text
        f = r.font
        f.name = FONT
        f.size = Pt(opt.get("size", size))
        f.bold = opt.get("bold", bold)
        f.italic = opt.get("italic", italic)
        f.color.rgb = rgb(opt.get("color", color))


def box(x, y, w, h, pal, lines, size=6.5, shape=MSO_SHAPE.ROUNDED_RECTANGLE, **kw):
    s = S.add_shape(shape, Cm(x), Cm(y), Cm(w), Cm(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = 0.18
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(pal[0])
    style_line(s, pal[1], 1.0)
    s.shadow.inherit = False
    set_text(s, lines, size=size, **kw)
    return s


def label(x, y, w, h, lines, size=5.5, bold=False, italic=False, color=BLACK, align=PP_ALIGN.CENTER,
          anchor=MSO_ANCHOR.MIDDLE):
    t = S.add_textbox(Cm(x), Cm(y), Cm(w), Cm(h))
    set_text(t, lines, size=size, bold=bold, italic=italic, color=color, align=align, anchor=anchor)
    return t


def arrow(x1, y1, x2, y2, color=BLACK, width=0.75, dash=None, head=True):
    c = S.add_connector(MSO_CONNECTOR.STRAIGHT, Cm(x1), Cm(y1), Cm(x2), Cm(y2))
    style_line(c, color, width, dash)
    c._element.spPr.append(etree.SubElement(c._element.spPr, qn("a:effectLst")))  # no theme shadow
    if head:
        ln = c.line._get_or_add_ln()
        tail = etree.SubElement(ln, qn("a:tailEnd"))
        tail.set("type", "triangle")
        tail.set("w", "sm")
        tail.set("len", "sm")
    return c


def cube(x, y, w, h, pal, depth=0.25):
    s = S.add_shape(MSO_SHAPE.CUBE, Cm(x), Cm(y), Cm(w), Cm(h))
    s.adjustments[0] = depth
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(pal[0])
    style_line(s, pal[1], 0.75)
    s.shadow.inherit = False
    return s


def picture(path, x, y, w, h):
    p = S.add_picture(str(path), Cm(x), Cm(y), Cm(w), Cm(h))
    p.line.color.rgb = rgb("404040")
    p.line.width = Pt(0.5)
    return p


def blue_shade(v: float) -> str:
    lo, hi = (0xF2, 0xF7, 0xFC), (0x0B, 0x3C, 0x7D)
    return "".join(f"{round(a + (b - a) * min(v / 0.9, 1)):02X}" for a, b in zip(lo, hi))


# ---------------------------------------------------------------- layout (cm)
yA, yB, yC = 1.30, 2.75, 4.20        # row centres

# 1) input
label(-0.05, 0.12, 2.45, 0.35, "MERGE Audio Complete", size=6, bold=True)
picture(WAVE, 0.20, 0.55, 1.95, 0.45)
picture(WAVE3, 0.20, 1.05, 1.95, 0.45)
label(0.05, 1.52, 2.25, 0.30, "3,554 clips (30 s, MP3)", size=5.5)
label(-0.05, 1.80, 2.45, 0.30, "split 2,490 / 532 / 532", size=5.5, italic=True)
# metadata icon: small table
for r in range(3):
    for c in range(4):
        cell = S.add_shape(MSO_SHAPE.RECTANGLE, Cm(0.55 + c * 0.32), Cm(3.55 + r * 0.22), Cm(0.32), Cm(0.22))
        cell.fill.solid()
        cell.fill.fore_color.rgb = rgb("E1D5E7" if r == 0 else "FFFFFF")
        style_line(cell, "9673A6", 0.5)
        cell.shadow.inherit = False
label(0.05, 4.25, 2.25, 0.30, "song metadata", size=5.5)

# 2) shared loader bar (audio only)
box(2.45, 0.55, 0.45, 2.75, YELLOW, "Loader: mono · 16 kHz · 30 s", size=5.8, vert="vert270")
arrow(2.15, yA - 0.5, 2.45, yA - 0.5)

# 3) train-only container
cont = S.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Cm(3.1), Cm(0.18), Cm(9.55), Cm(4.70))
cont.adjustments[0] = 0.05
cont.fill.solid()
cont.fill.fore_color.rgb = rgb("F7F7F7")
style_line(cont, "666666", 0.9, dash=MSO_LINE.DASH)
cont.shadow.inherit = False
label(3.1, 0.20, 9.55, 0.35, "Train-only fitting", size=7, bold=True)
for y, tag in ((yA, "R3"), (yB, "R4"), (yC, "R4")):
    label(3.15, y - 0.75, 1.2, 0.25, tag, size=5.5, italic=True, bold=True, color="555555",
          align=PP_ALIGN.LEFT)

# Row A: handcrafted features -> selection -> five classical models
cube(3.40, yA - 0.38, 0.35, 0.80, YELLOW, depth=0.45)
label(3.10, yA + 0.42, 1.0, 0.25, "[75]", size=5.5)
arrow(2.90, yA, 3.40, yA)
box(4.30, yA - 0.32, 2.15, 0.64, YELLOW, ["Feature selection", ("none · low_var · MI", {"bold": False, "size": 5.5})])
arrow(3.85, yA, 4.30, yA)
models = ["DT", "RF", "GNB", "LR", "SVM"]
xm = 7.00
for i, m in enumerate(models):
    box(xm + i * 1.02, yA - 0.27, 0.88, 0.54, BLUE, m, size=6.5)
label(xm - 0.05, yA + 0.30, 5.1, 0.28, "75 handcrafted features · GNB generative, others discriminative",
      size=5.2, italic=True, color="333333")
arrow(6.45, yA, 7.00, yA)

# Row B: log-Mel -> augmentation -> CNN
picture(LOGMEL, 3.30, yB - 0.40, 0.85, 0.65)
label(3.05, yB + 0.27, 1.35, 0.25, "[128 × 938]", size=5.5)
arrow(2.90, yB, 3.30, yB)
box(4.55, yB - 0.32, 1.90, 0.64, GREEN, ["Augmentation", ("SpecAug + shift", {"bold": False, "size": 5.5})])
arrow(4.15, yB, 4.55, yB)
# conv blocks as cubes: height shrinks, depth grows
xc = 7.00
for i, (h, w) in enumerate(((0.95, 0.22), (0.80, 0.32), (0.65, 0.42), (0.50, 0.52))):
    cube(xc, yB - h / 2, w + 0.20, h, BLUE, depth=0.30)
    if i < 3:
        arrow(xc + w + 0.20, yB + 0.05, xc + w + 0.42, yB + 0.05)
    xc += w + 0.42
label(7.0, yB + 0.48, 3.0, 0.25, "4 conv blocks (Conv–BN–ReLU–Pool)", size=5.2, italic=True, color="333333")
arrow(6.45, yB, 7.00, yB)
arrow(xc - 0.22, yB, xc + 0.05, yB)
box(xc + 0.05, yB - 0.25, 0.70, 0.50, BLUE, "GAP", size=6)
box(xc + 1.05, yB - 0.25, 0.80, 0.50, BLUE, "FC(4)", size=6)
arrow(xc + 0.75, yB, xc + 1.05, yB)
label(xc - 0.3, yB + 0.48, 2.5, 0.25, "389.8k params", size=5.2, italic=True, color="333333")

# Row C: metadata -> encoder -> MLP / references
arrow(1.85, yC - 0.38, 3.40, yC - 0.38, head=False)
arrow(3.40, yC - 0.38, 3.40, yC - 0.10)
cells = ["F8CECC", "DAE8FC", "FFFFFF", "DAE8FC", "FFFFFF", "FFFFFF", "DAE8FC", "FFFFFF"]
for i, col in enumerate(cells):
    c = S.add_shape(MSO_SHAPE.RECTANGLE, Cm(3.30 + i * 0.12), Cm(yC - 0.10), Cm(0.12), Cm(0.30))
    c.fill.solid()
    c.fill.fore_color.rgb = rgb(col)
    style_line(c, "6C8EBF", 0.4)
    c.shadow.inherit = False
label(2.95, yC + 0.22, 1.45, 0.25, "[29] Set 1 / [4] Set 0", size=5.2)
box(4.40, yC - 0.32, 2.05, 0.64, YELLOW, ["Safe encoder", ("impute · scale · multi-hot", {"bold": False, "size": 5.2})])
arrow(4.30, yC + 0.05, 4.40, yC + 0.05)
box(7.00, yC - 0.30, 1.60, 0.60, BLUE, "MLP", size=6.5)
box(8.85, yC - 0.27, 1.05, 0.54, GREY, "LR", size=6)
box(10.15, yC - 0.27, 1.15, 0.54, GREY, "ZeroR", size=6)
label(7.0, yC + 0.30, 4.4, 0.25, "Duration · Year · 25 genre flags · same-input references", size=5.2,
      italic=True, color="333333")
arrow(6.45, yC + 0.05, 7.00, yC + 0.05)

# 4) validation-only selection bar
box(12.85, 0.55, 0.50, 4.30, GREEN, "Val-only selection · early stop (Macro-F1)", size=5.8, vert="vert270")
for y, x0 in ((yA, 7.00 + 4 * 1.02 + 0.88), (yB, xc + 1.85), (yC, 11.30)):
    arrow(x0, y, 12.85, y)

# 5) frozen configs
box(13.65, yB - 0.45, 1.05, 0.90, GREY, ["Frozen", "configs", ("(YAML)", {"bold": False, "size": 5.2})], size=6)
arrow(13.35, yB, 13.65, yB)

# 6) one-time test evaluation
gate = S.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Cm(15.0), Cm(0.55), Cm(2.85), Cm(4.30))
gate.adjustments[0] = 0.06
gate.fill.solid()
gate.fill.fore_color.rgb = rgb("FFFFFF")
style_line(gate, RED, 1.0)
gate.shadow.inherit = False
label(15.0, 0.62, 2.85, 0.35, "Test once (n = 532)", size=6.5, bold=True, italic=True, color=RED)
arrow(14.70, yB, 15.0, yB)
cx, cy, cs = 15.55, 1.05, 0.40
for r in range(4):
    for c in range(4):
        cell = S.add_shape(MSO_SHAPE.RECTANGLE, Cm(cx + c * cs), Cm(cy + r * cs), Cm(cs), Cm(cs))
        cell.fill.solid()
        cell.fill.fore_color.rgb = rgb(blue_shade(CM[r][c]))
        style_line(cell, "FFFFFF", 0.3)
        cell.shadow.inherit = False
hl = S.add_shape(MSO_SHAPE.RECTANGLE, Cm(cx + 2 * cs), Cm(cy + 2 * cs), Cm(2 * cs), Cm(2 * cs))
hl.fill.background()
style_line(hl, RED, 0.9, dash=MSO_LINE.DASH)
hl.shadow.inherit = False
for i, q in enumerate(("Q1", "Q2", "Q3", "Q4")):
    label(cx - 0.45, cy + i * cs, 0.45, cs, q, size=5)
    label(cx + i * cs, cy + 4 * cs, cs, 0.25, q, size=5)
label(15.0, 2.95, 2.85, 0.25, "CNN (SpecAug+Shift) confusion", size=5.2, italic=True, color="333333")
label(15.05, 3.25, 2.75, 1.5, ["Macro-F1 (primary)", "95% bootstrap CI", "per-class F1 · Q3/Q4",
                                "duplicate & artist checks"], size=5.5, align=PP_ALIGN.CENTER)

# 7) held-out test split: red dashed bypass along the bottom
yb = 5.42
arrow(1.15, 4.55, 1.15, yb, color=RED, dash=MSO_LINE.DASH, head=False)
arrow(1.15, yb, 16.40, yb, color=RED, dash=MSO_LINE.DASH, head=False)
arrow(16.40, yb, 16.40, 4.85, color=RED, dash=MSO_LINE.DASH)
label(4.5, yb - 0.32, 8.0, 0.28, "test split held out, untouched until the configurations are frozen",
      size=5.5, italic=True, color=RED)

out = FIG / "fig2_pipeline_v2.pptx"
prs.save(out)
print("wrote", out)

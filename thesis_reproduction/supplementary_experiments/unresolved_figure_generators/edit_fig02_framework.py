r"""
Pixel-level revision of the original fig02_framework.png (supervisor comments).
Everything not listed below is left byte-identical.
  - noise output box/arrow: dashed grey -> solid (same footing as other outputs)
  - "noise estimate (auxiliary output)" label removed
  - loading-subtracted residual box, its arrows, magenta label removed
  - Stage-2 note on contributions absent from the synthetic model removed
  - "; example WTZR" removed
Output: fig02_framework_rev.png (same pixel size and dpi as the original)
"""
import os

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
src = Image.open(os.path.join(HERE, "fig02_framework.png")).convert("RGB")
dpi = src.info.get("dpi", (220, 220))
a = np.asarray(src).copy()
orig = a.copy()

BG1 = (228, 245, 253)     # Stage-1 panel
BG2 = (253, 241, 230)     # Stage-2 panel
WHITE = (254, 254, 254)


def fill(x0, x1, y0, y1, c):
    a[y0:y1 + 1, x0:x1 + 1] = c


def rowcopy(x0, x1, y0, y1, xs):
    """Vertical artefact: replace each row segment by the pixel at column xs."""
    for y in range(y0, y1 + 1):
        a[y, x0:x1 + 1] = orig[y, xs]


def colcopy(x0, x1, y0, y1, xsrc):
    """Horizontal artefact: replace each column segment by column xsrc."""
    for x in range(x0, x1 + 1):
        a[y0:y1 + 1, x] = orig[y0:y1 + 1, xsrc]


def is_magenta(p):
    r, g, b = int(p[0]), int(p[1]), int(p[2])
    return (r - g > 40) and (b - g > 15)


# ---------------------------------------------------------------- Stage 2
fill(322, 632, 655, 801, BG2)                 # residual box
fill(172, 190, 647, 740, BG2)                 # vertical magenta arrow
fill(172, 335, 719, 741, BG2)                 # horizontal magenta arrow + head
fill(612, 683, 722, 741, BG2)                 # dashed link right of the box
fill(685, 872, 648, 724, BG2)                 # magenta label
fill(893, 1421, 706, 792, BG2)                # note on absent contributions

# vertical dashed line x~672-678 from the Stage-1 bottom down to the box
for y in range(400, 722):
    if 550 <= y <= 576:                       # crosses the "selected stations" arrowhead
        for x in range(668, 682):
            r, g, b = (int(v) for v in orig[y, x])
            if is_magenta(orig[y, x]) or (r - g > 15 and b - g > -5
                                          and r + g + b < 700):
                a[y, x] = BG2
    else:
        a[y, 668:682] = orig[y, 664]

# horizontal dashed line just above the Stage-1 border, and up-arrow to Hector noise
colcopy(190, 684, 398, 418, 150)
rowcopy(190, 210, 362, 397, 186)

# "; example WTZR" -> ")"
paren = orig[521:550, 316:323].copy()
fill(176, 326, 521, 549, WHITE)
a[521:550, 176:183] = paren

# ---------------------------------------------------------------- Stage 1
fill(945, 1112, 351, 399, BG1)                # "noise estimate (auxiliary output)"

# noise box: clear the dashed frame, redraw a solid one, restore interior
inner = orig[297:342, 929:1125].copy()
fill(916, 1137, 286, 351, BG1)
fill(893, 921, 262, 332, BG1)                 # old dashed grey connector

S = 8                                         # supersampling for anti-aliasing
x0, y0, x1, y1 = 923, 290, 1130, 347
pw, ph = (x1 - x0 + 7) * S, (y1 - y0 + 7) * S
layer = Image.new("RGB", (pw, ph), BG1)
d = ImageDraw.Draw(layer)
d.rounded_rectangle([3 * S, 3 * S, (x1 - x0 + 3) * S, (y1 - y0 + 3) * S],
                    radius=10 * S, fill=WHITE, outline=(118, 118, 120),
                    width=int(2.6 * S))
layer = layer.resize((pw // S, ph // S), Image.LANCZOS)
a[y0 - 3:y0 - 3 + layer.height, x0 - 3:x0 - 3 + layer.width] = np.asarray(layer)
a[297:342, 929:1125] = inner

# solid black connector: extend the splitter and copy the HYDL arrow down
ARROW_Y, NEW_Y = 255, 319
splitter = orig[240, 894:905].copy()
for y in range(258, NEW_Y + 2):
    a[y, 894:905] = splitter
dy = NEW_Y - ARROW_Y
a[246 + dy:265 + dy, 894:922] = orig[246:265, 894:922]
a[NEW_Y + 3:265 + dy, 894:903] = BG1          # no splitter below the last branch

# ---------------------------------------------------------------- Stage 2 noise output
# Stage-2 output boxes: x 911-1142, NTAL 498-552, NTOL 558-612, HYDL 617-671
# (pitch ~59.5 px); arrows at y 525 / 585 / 643, splitter x ~883-886.
st1 = a.copy()                                # Stage-1 state incl. the new solid box
NB = (911, 677, 1142, 731)                    # new noise box
bx0, by0, bx1, by1 = NB
pw, ph = (bx1 - bx0 + 7) * S, (by1 - by0 + 7) * S
layer = Image.new("RGB", (pw, ph), BG2)
d = ImageDraw.Draw(layer)
d.rounded_rectangle([3 * S, 3 * S, (bx1 - bx0 + 3) * S, (by1 - by0 + 3) * S],
                    radius=9 * S, fill=WHITE, outline=(118, 118, 120),
                    width=int(2.7 * S))
layer = layer.resize((pw // S, ph // S), Image.LANCZOS)
a[by0 - 3:by0 - 3 + layer.height, bx0 - 3:bx0 - 3 + layer.width] = np.asarray(layer)
dy2 = 682 - 297                               # Stage-1 interior rows 297-341
a[297 + dy2:342 + dy2, 922:1002] = st1[297:342, 929:1009]    # n_hat_syn(t) label
a[297 + dy2:342 + dy2, 1016:1132] = st1[297:342, 1008:1124]  # noise trace

# connector: extend splitter, copy the HYDL arrow 60 px down
split_col = orig[600, 879:887].copy()
for y in range(640, 703):
    a[y, 879:887] = split_col
a[634 + 60:654 + 60, 878:911] = orig[634:654, 878:911]
a[641:647, 885:893] = orig[641:647, 885:893]  # rejoin HYDL shaft to the splitter

# ---------------------------------------------------------------- crop Stage 2
# bottom border (centre y 808, rounded corners) moved up to sit 25 px below the
# new box; the white margin below the border is kept at ~10 px.
KEEP = 736                                    # rows 0..KEEP-1 unchanged
strip = a[785:820].copy()                     # side borders, corners, bottom border
a = np.concatenate([a[:KEEP], strip], axis=0)

out = os.path.join(HERE, "fig02_framework_rev.png")
tmp = out + ".tmp.png"
Image.fromarray(a).save(tmp, dpi=dpi)
os.replace(tmp, out)
print("Saved", out, a.shape)

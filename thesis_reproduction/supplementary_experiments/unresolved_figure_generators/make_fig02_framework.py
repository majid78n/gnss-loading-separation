r"""
Fig. 2 -- two-stage source-separation framework (revised after supervisor
comments):
  1. synthetic-noise estimate drawn as a regular output, like NTAL/NTOL/HYDL
  2. loading-subtracted-residual box and its arrows removed
  3. explanatory note on contributions absent from the synthetic model removed
Drawn at final full-page width (7.2 in). Output: fig02_framework_rev.{png,pdf}
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

OUT = os.path.dirname(os.path.abspath(__file__))
W, H = 1440, 712                      # drawing units (px-like), y downwards
FIG_W = 7.2
plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "dejavusans",
                     "font.size": 6.5})

C = dict(ntal="#1d4f9e", ntol="#22b0e6", hydl="#2e9a2e", noise="#8a8a8a",
         p1f="#eaf3fb", p1e="#a9cbe9", p2f="#fdf2e9", p2e="#efbd93",
         nnf="#d8e9f8", nne="#2f72b8", evf="#eef8ea", eve="#4aa84a",
         cmf="#fdecef", cme="#de4a6c", b1="#3a7bc2", b2="#b0581f", txt="#1a1a1a")

fig = plt.figure(figsize=(FIG_W, FIG_W * H / W))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")
LW = 0.8


def box(x0, y0, x1, y1, fc, ec, lw=LW, r=10, ls="-", z=2):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def arrow(p0, p1, color="black", lw=LW, z=3):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=6,
                                 color=color, lw=lw, shrinkA=0, shrinkB=0,
                                 zorder=z))


def line(xs, ys, color="black", lw=LW, z=3):
    ax.plot(xs, ys, color=color, lw=lw, zorder=z, solid_capstyle="butt")


def text(x, y, s, size=6.5, color=C["txt"], ha="left", va="center", **kw):
    ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, zorder=5, **kw)


# ------------------------------------------------------------ schematic series
rng = np.random.default_rng(7)
N = 400
t = np.linspace(0, 1, N)


def ar1(phi, n=N, seed=None):
    r = np.random.default_rng(seed)
    e = r.standard_normal(n)
    y = np.zeros(n)
    for i in range(1, n):
        y[i] = phi * y[i - 1] + e[i]
    return (y - y.mean()) / y.std()


S = dict(
    ntal=ar1(0.55, seed=1),
    ntol=0.45 * ar1(0.5, seed=2),
    hydl=np.sin(2 * np.pi * 3.2 * t - 1.2) + 0.08 * ar1(0.6, seed=3),
    noise=0.8 * ar1(0.75, seed=4),
)
S["x"] = (0.55 * S["ntal"] + 0.6 * S["ntol"] + 0.7 * S["hydl"] + 0.8 * S["noise"]
          + 0.6 * ar1(0.995, seed=5))
S["y"] = (0.55 * ar1(0.55, seed=11) + 0.5 * np.sin(2 * np.pi * 3.2 * t - 0.6)
          + 0.8 * ar1(0.8, seed=12) + 0.6 * ar1(0.995, seed=13))
EST = {k: S[k] + 0.12 * ar1(0.3, seed=20 + i)
       for i, k in enumerate(["ntal", "ntol", "hydl", "noise"])}
EST2 = dict(ntal=ar1(0.55, seed=31), ntol=0.45 * ar1(0.5, seed=32),
            hydl=np.sin(2 * np.pi * 2.6 * t - 0.4) + 0.08 * ar1(0.6, seed=33))


def sig(x0, x1, yc, amp, s, color, lw=0.45):
    s = s / np.max(np.abs(s))
    ax.plot(np.linspace(x0, x1, len(s)), yc - amp * s, color=color, lw=lw,
            zorder=4, solid_joinstyle="round")


AMP = dict(ntol=0.45)

# ================================================================ STAGE 1
box(8, 5, 1432, 410, C["p1f"], C["p1e"], r=14, z=0)
ax.add_patch(Circle((40, 30), 17, fc=C["b1"], ec="none", zorder=4))
text(40, 31, "1", 9, "white", ha="center", weight="bold")
text(72, 30, "Stage 1:  Closed-loop simulation (1° land cells)", 9.5, weight="bold")
text(22, 72, "ESMGFZ loading products", 6.8)

rows = [("ntal", r"NTAL$(t)$", 130, 20),
        ("ntol", r"NTOL$(t)$", 190, 8),
        ("hydl", r"HYDL$(t)$", 250, 15),
        ("noise", r"$n_{\mathrm{syn}}(t)$", 315, 18)]
SX = (380, 232)                                   # summation node
for k, lab, y, a in rows:
    text(30, y, lab, 7, C[k])
    sig(132, 322, y, a, S[k], C[k], lw=0.5)
    arrow((332, y), (SX[0] - 19 * np.cos(np.arctan2(SX[1] - y, SX[0] - 332)),
                     SX[1] - 19 * np.sin(np.arctan2(SX[1] - y, SX[0] - 332))))
text(227, 348, "Hector noise", 6.5, C["noise"], ha="center")
ax.add_patch(Circle(SX, 18, fc="white", ec="black", lw=LW, zorder=4))
text(SX[0], SX[1] + 1, r"$\Sigma$", 9, ha="center")
arrow((SX[0] + 18, SX[1]), (440, SX[1]))

text(549, 138, "Synthetic observation", 7, ha="center")
box(440, 155, 658, 300, "white", "#555555", r=6)
text(452, 178, r"$x(t)$", 7.5)
sig(452, 648, 245, 32, S["x"], "black", lw=0.5)
arrow((658, 228), (690, 228))

box(690, 155, 875, 300, C["nnf"], C["nne"], lw=1.0, r=10)
text(782, 214, r"PatchFormer $f_{\theta}$", 8, ha="center", weight="bold")
text(782, 244, "training", 6.8, ha="center")

# four estimated outputs, all on the same footing
OB = [("ntal", r"$\widehat{\mathrm{NTAL}}(t)$", 102, 150),
      ("ntol", r"$\widehat{\mathrm{NTOL}}(t)$", 162, 210),
      ("hydl", r"$\widehat{\mathrm{HYDL}}(t)$", 222, 278),
      ("noise", r"$\hat{n}_{\mathrm{syn}}(t)$", 290, 338)]
text(1027, 82, "Estimated components", 6.8, ha="center")
BX0, BX1, SPL = 925, 1130, 900
line([875, SPL], [228, 228])
line([SPL, SPL], [(OB[0][2] + OB[0][3]) / 2, (OB[-1][2] + OB[-1][3]) / 2])
for k, lab, y0, y1 in OB:
    yc = (y0 + y1) / 2
    arrow((SPL, yc), (BX0, yc))
    box(BX0, y0, BX1, y1, "white", C[k], lw=1.0, r=6)
    text(BX0 + 10, yc, lab, 7, C[k])
    sig(1030, 1120, yc, (y1 - y0) * 0.3 * AMP.get(k, 1),
        EST[k] if k != "hydl" else EST[k][:250], C[k], lw=0.45)
MRG = 1152
for k, lab, y0, y1 in OB:
    line([BX1, MRG], [(y0 + y1) / 2] * 2)
line([MRG, MRG], [(OB[0][2] + OB[0][3]) / 2, (OB[-1][2] + OB[-1][3]) / 2])
arrow((MRG, 220), (1178, 220))
box(1178, 148, 1415, 292, C["evf"], C["eve"], lw=1.0, r=10)
text(1296, 195, "Evaluation against\nknown components", 7.5, ha="center",
     weight="bold", linespacing=1.15)
text(1296, 250, "ground truth available", 6.5, ha="center")

# trained weights
arrow((782, 300), (782, 496), color=C["nne"], lw=1.1)
text(792, 392, r"trained weights $\theta$", 6.8, C["nne"])

# ================================================================ STAGE 2
box(8, 432, 1432, 707, C["p2f"], C["p2e"], r=14, z=0)
ax.add_patch(Circle((40, 462), 17, fc=C["b2"], ec="none", zorder=4))
text(40, 463, "2", 9, "white", ha="center", weight="bold")
text(72, 462, "Stage 2:  Application to real GNSS data", 9.5, weight="bold")

box(30, 498, 350, 668, "white", "#555555", r=6)
text(42, 518, "Preprocessed GNSS vertical series", 6.8)
text(42, 540, "(5,044 stations; example WTZR)", 6.8)
text(42, 568, r"$y_s(t)$", 7.5)
sig(42, 340, 620, 32, S["y"], "black", lw=0.5)
arrow((350, 583), (690, 583))
text(520, 570, "a few selected stations", 6.8, ha="center")

box(690, 496, 875, 670, C["nnf"], C["nne"], lw=1.0, r=10)
text(782, 568, r"Trained $f_{\theta}$", 8, ha="center", weight="bold")
text(782, 598, "no retraining", 6.8, ha="center")

OB2 = [("ntal", r"$\widehat{\mathrm{NTAL}}(t)$", 502, 552),
       ("ntol", r"$\widehat{\mathrm{NTOL}}(t)$", 560, 608),
       ("hydl", r"$\widehat{\mathrm{HYDL}}(t)$", 616, 668)]
text(1027, 484, "Estimated components", 6.8, ha="center")
line([875, SPL], [583, 583])
line([SPL, SPL], [527, 642])
for k, lab, y0, y1 in OB2:
    yc = (y0 + y1) / 2
    arrow((SPL, yc), (BX0, yc))
    box(BX0, y0, BX1, y1, "white", C[k], lw=1.0, r=6)
    text(BX0 + 10, yc, lab, 7, C[k])
    sig(1030, 1120, yc, (y1 - y0) * 0.3 * AMP.get(k, 1),
        EST2[k] if k != "hydl" else EST2[k][:250], C[k], lw=0.45)
for k, lab, y0, y1 in OB2:
    line([BX1, MRG], [(y0 + y1) / 2] * 2)
line([MRG, MRG], [527, 642])
arrow((MRG, 584), (1178, 584))
box(1178, 505, 1415, 665, C["cmf"], C["cme"], lw=1.0, r=10)
text(1296, 562, "Comparison with\nindependent\nloading models", 7.5,
     ha="center", weight="bold", linespacing=1.15)
text(1296, 628, "consistency check,\nno ground truth", 6.5, ha="center",
     linespacing=1.15)

for ext, kw in (("png", dict(dpi=600)), ("pdf", {})):
    p = os.path.join(OUT, f"fig02_framework_rev.{ext}")
    fig.savefig(p, facecolor="white", **kw)
    print("Saved", p)

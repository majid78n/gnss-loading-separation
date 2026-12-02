r"""p2_realgnss_figures.py -- figures of the expanded real-GNSS section.
fig08_igs625_maps.png      : copy of the IGS-625 class maps (IGS625 report, Fig. I1)
fig09_realgnss_factors.png : (a) r and (b) std ratio vs signal strength; (c) time scales; (d) distance to the coast (IGS-625)
figD1_igs625_tiers.png     : copy of the IGS-625 tier maps (IGS625 report, Fig. I2)
figD2_ngl5044_maps.png     : copy of the NGL-5,044 class maps (NGL report, Fig. R1)
figD3_ngl_vs_igs_625.png   : station-wise r, NGL vs IGS input at the 625 stations
figD4_masking.png          : copy of the masking-experiment figure (NGL report, Fig. R10)"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

FIG = Path(r"G:\Thesis\GRACE_integration\manuscript_tex\figures")
I = pd.read_csv(r"G:\Thesis\IGS625_RealGNSS_Report\data\station_stats_igs625.csv")
G = pd.read_csv(r"G:\Thesis\NGL5044_RealGNSS_Report\data\station_stats_ngl5044.csv").set_index("station")
N = json.load(open(r"G:\Thesis\GRACE_integration\data\numbers_realgnss.json"))
CC = pd.read_csv(r"G:\Thesis\IGS625_RealGNSS_Report\data\coast_classes_compare.csv")
COL = {"HYDL": "#0072B2", "NTAL": "#D55E00", "NTOL": "#009E73"}
REF = {"HYDL": "MERRA-2", "NTAL": "ERA5 IB", "NTOL": "ECCO2"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "savefig.dpi": 300, "font.family": "DejaVu Sans"})
TF = FuncFormatter(lambda v, _: (f"{v:.2f}".rstrip("0").rstrip(".") if abs(v) > 1e-12 else "0").replace("-", "\u2212"))


def fmt(v):
    return f"{v:.2f}".rstrip("0").rstrip(".")


shutil.copy(r"G:\Thesis\IGS625_RealGNSS_Report\figures\I1_class_maps_r_relrmse_625.png", FIG / "fig08_igs625_maps.png")
shutil.copy(r"G:\Thesis\IGS625_RealGNSS_Report\figures\I2_tier_maps_625.png", FIG / "figD1_igs625_tiers.png")
shutil.copy(r"G:\Thesis\NGL5044_RealGNSS_Report\figures\R1_class_maps_r_relrmse.png", FIG / "figD2_ngl5044_maps.png")
shutil.copy(r"G:\Thesis\NGL5044_RealGNSS_Report\figures\R10_masking_experiment.png", FIG / "figD4_masking.png")

fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6))
# (a), (b) signal strength
for c in ("HYDL", "NTAL", "NTOL"):
    o = N[f"IGS625_{c}"]
    axs[0, 0].plot(o["quintile_varratio"], o["quintile_r"], "o-", color=COL[c], ms=4, lw=1.4, label=f"{c} vs {REF[c]}")
    axs[0, 1].plot(o["quintile_varratio"], o["quintile_std_ratio"], "o-", color=COL[c], ms=4, lw=1.4, label=c)
for ax, lab, t in ((axs[0, 0], "median correlation r", "(a) correlation vs signal strength"),
                   (axs[0, 1], "median std ratio (estimate / reference)", "(b) amplitude vs signal strength")):
    ax.set_xscale("log"); ax.set_xlabel("reference variance / input variance (quintile medians)"); ax.set_ylabel(lab)
    ax.set_title(t, loc="left"); ax.grid(color="0.9", lw=0.5); ax.yaxis.set_major_formatter(TF)
axs[0, 1].axhline(1, color="0.5", lw=0.6, ls=":"); axs[0, 0].set_ylim(0, 1); axs[0, 0].legend(fontsize=6.8, frameon=False, loc="lower right")
# (c) time scales
ax = axs[1, 0]
groups = [("NTAL", "long", "NTAL\n31-d\nmean"), ("NTAL", "short", "NTAL\nremainder"), ("NTOL", "long", "NTOL\n31-d\nmean"), ("NTOL", "short", "NTOL\nremainder"),
          ("HYDL", "seasonal", "HYDL\nseasonal\nfit"), ("HYDL", "nonseasonal", "HYDL\nremainder")]
x = np.arange(len(groups)); w = 0.38
rv = [N[f"IGS625_{c}"][f"{b}_r"] for c, b, _ in groups]
sv = [N[f"IGS625_{c}"][f"{b}_sr"] for c, b, _ in groups]
ax.bar(x - w / 2, rv, w, color=[COL[c] for c, _, _ in groups], label="correlation r")
ax.bar(x + w / 2, sv, w, color=[COL[c] for c, _, _ in groups], alpha=0.4, hatch="////", edgecolor="white", label="std ratio")
for xi, a_, b_ in zip(x, rv, sv):
    ax.text(xi - w / 2, a_ + 0.02, fmt(a_), ha="center", fontsize=6); ax.text(xi + w / 2, b_ + 0.02, fmt(b_), ha="center", fontsize=6)
ax.set_xticks(x); ax.set_xticklabels([g[2] for g in groups], fontsize=6.3); ax.set_ylim(0, 1.15); ax.axhline(1, color="0.5", lw=0.6, ls=":")
ax.yaxis.set_major_formatter(TF); ax.grid(axis="y", color="0.9", lw=0.5); ax.set_axisbelow(True)
ax.set_title("(c) r (solid) and std ratio (hatched) by time-domain split", loc="left")
# (d) coast distance
ax = axs[1, 1]
labs = ["< 50 km", "50–300 km", "> 300 km"]; x = np.arange(3); w = 0.26
for k, c in enumerate(("HYDL", "NTAL", "NTOL")):
    q = CC[(CC.run == "IGS 625") & (CC.component == c)].set_index("coast_class").loc[labs]
    xs = x + (k - 1) * w
    ax.bar(xs, q.median_r, w, color=COL[c], label=c)
    for xi, v in zip(xs, q.median_r):
        ax.text(xi, v + 0.015, fmt(v), ha="center", fontsize=6)
n = CC[(CC.run == "IGS 625") & (CC.component == "HYDL")].set_index("coast_class").loc[labs, "n"].values
ax.set_xticks(x); ax.set_xticklabels([f"{l}\n(n = {k})" for l, k in zip(labs, n)], fontsize=7); ax.set_ylim(0, 1)
ax.set_ylabel("median correlation r"); ax.set_xlabel("distance to the coast"); ax.yaxis.set_major_formatter(TF)
ax.grid(axis="y", color="0.9", lw=0.5); ax.set_axisbelow(True); ax.legend(fontsize=6.8, frameon=False, ncol=3, loc="upper left")
ax.set_title("(d) agreement vs distance to the coast", loc="left")
fig.tight_layout(); fig.savefig(FIG / "fig09_realgnss_factors.png"); plt.close(fig)

# D3 NGL vs IGS at the 625 stations
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
PRI = {"HYDL": "MERRA2", "NTAL": "ERA5_IB", "NTOL": "ECCO2"}
for ax, c in zip(axs, ("HYDL", "NTAL", "NTOL")):
    a = G.reindex(I.station)[f"{c}_vs_{PRI[c]}_r"].values; b = I[f"{c}_r"].values
    ax.scatter(a, b, s=4, color="0.3", alpha=0.6, edgecolors="none"); ax.plot([-0.5, 1], [-0.5, 1], color=COL[c], lw=0.9)
    p = N["paired_625"][c]
    ax.set_title(f"{c}: NGL {fmt(p['median_ngl'])}, IGS {fmt(p['median_igs'])}; ρ = {fmt(p['spearman'])}", loc="left", fontsize=7.4)
    ax.set_xlim(-0.4, 1); ax.set_ylim(-0.4, 1); ax.set_xlabel("r, NGL input"); ax.grid(color="0.9", lw=0.5)
    ax.xaxis.set_major_formatter(TF); ax.yaxis.set_major_formatter(TF)
axs[0].set_ylabel("r, IGS input")
fig.tight_layout(); fig.savefig(FIG / "figD3_ngl_vs_igs_625.png"); plt.close(fig)
print("done")

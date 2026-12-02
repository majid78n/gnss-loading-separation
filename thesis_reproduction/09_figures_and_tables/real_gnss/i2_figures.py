r"""i2_figures.py -- maps and plots for the 625 IGS stations (same conventions as the NGL 5,044 report)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import cartopy.crs as ccrs
import cartopy.feature as cfeature

D = Path(r"G:\Thesis\IGS625_RealGNSS_Report\data"); F = Path(r"G:\Thesis\IGS625_RealGNSS_Report\figures")
T = pd.read_csv(D / "station_stats_igs625.csv"); N = json.load(open(D / "numbers_igs625.json"))
COMP = ("HYDL", "NTAL", "NTOL"); DISP = {"HYDL": "MERRA-2", "NTAL": "ERA5 IB", "NTOL": "ECCO2"}
QCOL = ["#d73027", "#fdae61", "#74add1", "#313695"]; TCOL = ["#d73027", "#fdae61", "#313695"]
EST = "#D55E00"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "savefig.dpi": 300, "font.family": "DejaVu Sans"})
TF = FuncFormatter(lambda v, _: (f"{v:.2f}".rstrip("0").rstrip(".") if abs(v) > 1e-12 else "0").replace("-", "\u2212"))


def fmt(v):
    return f"{v:.2f}".rstrip("0").rstrip(".")


def cls_r(v):
    return np.select([v > 0.9, v > 0.7, v > 0.5], [3, 2, 1], 0)


def cls_rel(v):
    return np.select([v < 0.5, v < 0.7, v < 1.0], [3, 2, 1], 0)


def smap(ax, cls, colors, isl):
    ax.set_global(); ax.add_feature(cfeature.LAND, facecolor="0.9", edgecolor="none"); ax.coastlines(lw=0.25, color="0.55")
    o = np.random.default_rng(0).permutation(len(cls))
    col = np.array(colors, dtype=object)[cls[o]].tolist()
    for m_, mk, sz in ((~isl[o], "o", 9), (isl[o], "^", 14)):
        ax.scatter(T.lon.values[o][m_], T.lat.values[o][m_], s=sz, marker=mk, color=[c for c, k in zip(col, m_) if k],
                   transform=ccrs.PlateCarree(), edgecolors="0.15", linewidths=0.15, zorder=3)


def bar(fig, rect, cls, colors):
    ax = fig.add_axes(rect); fr = np.array([(cls == c).mean() for c in range(len(colors))]); left = 0
    for c in range(len(colors)):
        ax.barh(0, fr[c], left=left, color=colors[c], edgecolor="white", lw=0.8, height=0.8)
        if fr[c] >= 0.07:
            ax.text(left + fr[c] / 2, 0, f"{100 * fr[c]:.0f}%", ha="center", va="center", fontsize=6.5,
                    color="white" if c in (0, len(colors) - 1) else "black")
        left += fr[c]
    ax.set_xlim(0, 1); ax.axis("off")


isl = T.island.values.astype(bool)
# ------------------------------------------------------------------ I1 class maps
fig = plt.figure(figsize=(7.2, 8.6))
for i, c in enumerate(COMP):
    for j, (col, fn, lab) in enumerate(((f"{c}_r", cls_r, "correlation"), (f"{c}_rel", cls_rel, "relative RMSE"))):
        x0, y0 = 0.02 + j * 0.49, 0.71 - i * 0.315
        ax = fig.add_axes([x0, y0, 0.46, 0.23], projection=ccrs.Robinson())
        v = T[col].values; cl = cls_r(v) if j == 0 else cls_rel(v)
        smap(ax, cl, QCOL, isl)
        ax.set_title(f"({'abcdef'[2 * i + j]}) {c} vs {DISP[c]}: {lab} (median {fmt(np.nanmedian(v))})", loc="left", fontsize=7.8)
        bar(fig, [x0 + 0.04, y0 - 0.028, 0.38, 0.02], cl, QCOL)
fig.legend(handles=[Patch(color=QCOL[k], label=l) for k, l in enumerate(["poor (r < 0.5 | rel. RMSE > 1)", "moderate (0.5–0.7 | 0.7–1)",
                                                                           "good (0.7–0.9 | 0.5–0.7)", "very good (> 0.9 | < 0.5)"])]
           + [Line2D([], [], marker="^", ls="", color="0.5", label="island station")],
           loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), fontsize=7, frameon=False,
           title="agreement class (correlation | relative RMSE); bars: share of the 625 stations", title_fontsize=7.5)
fig.savefig(F / "I1_class_maps_r_relrmse_625.png", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ I2 tier maps
THR = {"HYDL": "good: r > 0.7 & rel. RMSE < 0.7; moderate: r > 0.5 & < 1", "NTAL": "good: r > 0.7 & rel. RMSE < 0.7; moderate: r > 0.5 & < 1",
       "NTOL": "good: r > 0.6 & rel. RMSE < 0.8; moderate: r > 0.4 & < 1"}
fig = plt.figure(figsize=(7.2, 8.6))
for i, c in enumerate(COMP):
    ax = fig.add_axes([0.12, 0.705 - i * 0.335, 0.76, 0.245], projection=ccrs.Robinson())
    tier = T[f"{c}_tier"].map({"Poor": 0, "Moderate": 1, "Good": 2}).values.astype(int)
    smap(ax, tier, TCOL, isl)
    ax.set_title(f"({'abc'[i]}) {c} vs {DISP[c]} — {THR[c]}", loc="left", fontsize=7.8)
    bar(fig, [0.22, 0.672 - i * 0.335, 0.56, 0.02], tier, TCOL)
fig.legend(handles=[Patch(color=TCOL[k], label=l) for k, l in ((2, "Good"), (1, "Moderate"), (0, "Poor"))],
           loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.035), fontsize=7.5, frameon=False)
fig.savefig(F / "I2_tier_maps_625.png", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ I3 regional zoom (Europe, North America)
fig = plt.figure(figsize=(7.2, 7.4))
regions = [("Europe", [-12, 35, 34, 62]), ("North America", [-130, -60, 22, 56])]
for i, c in enumerate(COMP):
    for j, (rname, ext) in enumerate(regions):
        ax = fig.add_axes([0.02 + j * 0.5, 0.69 - i * 0.32, 0.46, 0.27], projection=ccrs.PlateCarree())
        ax.set_extent(ext, ccrs.PlateCarree()); ax.add_feature(cfeature.LAND, facecolor="0.9"); ax.coastlines(lw=0.3, color="0.5")
        ax.add_feature(cfeature.BORDERS, lw=0.2, edgecolor="0.7")
        cl = cls_r(T[f"{c}_r"].values); inn = (T.lon.between(ext[0], ext[1]) & T.lat.between(ext[2], ext[3])).values
        ax.scatter(T.lon[inn], T.lat[inn], s=16, color=np.array(QCOL, dtype=object)[cl[inn]].tolist(), edgecolors="0.15", lw=0.2,
                   transform=ccrs.PlateCarree(), zorder=3)
        ax.set_title(f"({'abcdef'[2 * i + j]}) {c} vs {DISP[c]}, {rname} ({int(inn.sum())} stations; median r {fmt(np.nanmedian(T.loc[inn, f'{c}_r']))})",
                     loc="left", fontsize=7.4)
fig.legend(handles=[Patch(color=QCOL[k], label=l) for k, l in enumerate(["r < 0.5", "0.5–0.7", "0.7–0.9", "> 0.9"])],
           loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0), fontsize=7.5, frameon=False, title="correlation with the reference")
fig.savefig(F / "I3_regional_zoom_625.png", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ I4 signal strength
fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.3), sharex="col")
for j, c in enumerate(COMP):
    q = T[[f"{c}_varratio", f"{c}_r", f"{c}_std_ratio"]].dropna(); q["bin"] = pd.qcut(q[f"{c}_varratio"], 5, labels=False)
    g = q.groupby("bin"); xm = g[f"{c}_varratio"].median()
    for k, (col, lab, ref) in enumerate(((f"{c}_r", "correlation r", None), (f"{c}_std_ratio", "std ratio (estimate / reference)", 1))):
        ax = axs[k, j]
        ax.fill_between(xm, g[col].quantile(.25), g[col].quantile(.75), color=EST, alpha=0.2, lw=0)
        ax.plot(xm, g[col].median(), "o-", color=EST, ms=3.5, lw=1.3)
        if ref:
            ax.axhline(ref, color="0.5", lw=0.6, ls=":")
        ax.set_xscale("log"); ax.grid(color="0.9", lw=0.5); ax.yaxis.set_major_formatter(TF)
        if j == 0:
            ax.set_ylabel(lab)
        if k == 0:
            ax.set_title(f"({'abc'[j]}) {c} vs {DISP[c]} (Spearman {fmt(N[c]['spearman_varratio_r'])})", loc="left", fontsize=7.2)
        else:
            ax.set_xlabel("reference variance / input variance")
fig.tight_layout(); fig.savefig(F / "I4_signal_strength_625.png"); plt.close(fig)

# ------------------------------------------------------------------ I5 time scales
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
spec = [("NTAL", [("long", "> 30 d"), ("short", "< 30 d")]), ("NTOL", [("long", "> 30 d"), ("short", "< 30 d")]),
        ("HYDL", [("seasonal", "seasonal"), ("nonseasonal", "non-seasonal")])]
for ax, (c, bands) in zip(axs, spec):
    x = np.arange(2); w = 0.36
    rv = [T[f"{c}_{b}_r"].median() for b, _ in bands]; sv = [T[f"{c}_{b}_std_ratio"].median() for b, _ in bands]
    vs = [T[f"{c}_{b}_varshare"].median() for b, _ in bands]
    ax.bar(x - w / 2, rv, w, color=EST, label="correlation r"); ax.bar(x + w / 2, sv, w, color="0.6", label="std ratio")
    for xi, a_, b_ in zip(x, rv, sv):
        ax.text(xi - w / 2, a_ + 0.02, fmt(a_), ha="center", fontsize=6.5); ax.text(xi + w / 2, b_ + 0.02, fmt(b_), ha="center", fontsize=6.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{l}\n({100 * v:.0f}% of ref. var.)" for (_, l), v in zip(bands, vs)], fontsize=6.8)
    ax.axhline(1, color="0.5", lw=0.6, ls=":"); ax.set_ylim(0, 1.25); ax.yaxis.set_major_formatter(TF)
    ax.set_title(f"{c} vs {DISP[c]}", loc="left"); ax.grid(axis="y", color="0.9", lw=0.5); ax.set_axisbelow(True)
axs[0].legend(fontsize=6.5, frameon=False, loc="upper right")
fig.tight_layout(); fig.savefig(F / "I5_time_scales_625.png"); plt.close(fig)

# ------------------------------------------------------------------ I6 coverage and latitude
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
cb = pd.cut(T.coverage, [0, 0.4, 0.6, 0.8, 1.01], right=False)
for c, col in (("HYDL", "#0072B2"), ("NTAL", EST), ("NTOL", "#009E73")):
    g = T.groupby(cb, observed=True)[f"{c}_std_ratio"]
    axs[0].plot([iv.mid for iv in g.median().index], g.median().values, "o-", color=col, ms=4, label=c)
    b = pd.cut(T.lat, np.arange(-50, 81, 10)); g2 = T.groupby(b, observed=True)[f"{c}_r"]; ok = g2.size() >= 10
    axs[1].plot(np.array([iv.mid for iv in g2.median().index])[ok.values], g2.median().values[ok.values], "o-", color=col, ms=3.5, label=c)
axs[0].axhline(1, color="0.5", lw=0.6, ls=":"); axs[0].set_xlabel("observed fraction of the 2000–2022 window")
axs[0].set_ylabel("median std ratio (estimate / ref.)"); axs[0].set_title("(a) amplitude vs data coverage", loc="left")
axs[1].set_xlabel("latitude (10° bands, ≥ 10 stations)"); axs[1].set_ylabel("median correlation r"); axs[1].set_title("(b) correlation vs latitude", loc="left")
for ax in axs:
    ax.grid(color="0.9", lw=0.5); ax.yaxis.set_major_formatter(TF); ax.legend(fontsize=6.8, frameon=False)
axs[0].xaxis.set_major_formatter(TF)
fig.tight_layout(); fig.savefig(F / "I6_coverage_latitude_625.png"); plt.close(fig)

# ------------------------------------------------------------------ I7 context: medians IGS-625 vs NGL vs ESMGFZ
fig, ax = plt.subplots(figsize=(7.2, 3.1))
x = np.arange(3); w = 0.2
series = [("IGS input, 625 stations", [N[c]["median_r"] for c in COMP], EST),
          ("NGL input, same 625 stations", [N[c]["ngl_same_stations_median_r"] for c in COMP], "#E69F00"),
          ("NGL input, all 5,044 stations", [N[c]["ngl_all_median_r"] for c in COMP], "0.55"),
          ("ESMGFZ training product vs reference (625)", [N[c]["esmgfz_r"] for c in COMP], "#009E73")]
for k, (lab, vals, col) in enumerate(series):
    xs = x + (k - 1.5) * w
    ax.bar(xs, vals, w, color=col, label=lab)
    for xi, v in zip(xs, vals):
        ax.text(xi, v + 0.015, fmt(v), ha="center", fontsize=6.3)
ax.set_xticks(x); ax.set_xticklabels([f"{c} vs {DISP[c]}" for c in COMP]); ax.set_ylim(0, 1.12); ax.set_ylabel("median correlation r")
ax.yaxis.set_major_formatter(TF); ax.grid(axis="y", color="0.9", lw=0.5); ax.set_axisbelow(True)
ax.legend(fontsize=6.5, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
fig.tight_layout(); fig.savefig(F / "I7_context_medians_625.png"); plt.close(fig)
print("figures done")

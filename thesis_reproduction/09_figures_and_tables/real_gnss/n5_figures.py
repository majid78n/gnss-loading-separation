r"""n5_figures.py -- figures of the NGL 5,044-station real-data report (PNG, 300 dpi).
Colour conventions: agreement classes poor/moderate/good/very good = red/orange/light blue/dark blue (as Fig. 8 of
the integrated manuscript); estimate = orange, references/models = black/grey/green."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import cartopy.crs as ccrs
import cartopy.feature as cfeature

D = Path(r"G:\Thesis\NGL5044_RealGNSS_Report\data"); F = Path(r"G:\Thesis\NGL5044_RealGNSS_Report\figures")
T = pd.read_csv(D / "station_stats_ngl5044.csv")
N = json.load(open(D / "numbers.json"))
PRI = {"HYDL": "MERRA2", "NTAL": "ERA5_IB", "NTOL": "ECCO2"}
DISP = {"MERRA2": "MERRA-2", "ERA5_IB": "ERA5 IB", "ECCO2": "ECCO2", "GLDAS2": "GLDAS-2", "ERA5_TUGO": "ERA5 TUGO", "GLORYS": "GLORYS"}
SEC = {"HYDL": "GLDAS2", "NTAL": "ERA5_TUGO", "NTOL": "GLORYS"}
QCOL = ["#d73027", "#fdae61", "#74add1", "#313695"]
EST, ESM, REF2 = "#D55E00", "#009E73", "0.35"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "savefig.dpi": 300, "font.family": "DejaVu Sans"})
TF = FuncFormatter(lambda v, _: (f"{v:.2f}".rstrip("0").rstrip(".") if abs(v) > 1e-12 else "0").replace("-", "\u2212"))


def fmt(v):
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return s


def cls_r(v):
    return np.select([v > 0.9, v > 0.7, v > 0.5], [3, 2, 1], 0)


def cls_rel(v):
    return np.select([v < 0.5, v < 0.7, v < 1.0], [3, 2, 1], 0)


def class_map(ax, lat, lon, cls, colors):
    ax.set_global(); ax.add_feature(cfeature.LAND, facecolor="0.9", edgecolor="none"); ax.coastlines(lw=0.25, color="0.55")
    o = np.random.default_rng(0).permutation(len(cls))                # random drawing order: no class hides another
    ax.scatter(np.asarray(lon)[o], np.asarray(lat)[o], s=3.2, color=np.array(colors, dtype=object)[np.asarray(cls)[o]].tolist(),
               transform=ccrs.PlateCarree(), edgecolors="none", zorder=3)


def bar(fig, rect, cls, colors, labels=None):
    ax = fig.add_axes(rect); fr = np.array([(cls == c).mean() for c in range(len(colors))]); left = 0
    for c in range(len(colors)):
        ax.barh(0, fr[c], left=left, color=colors[c], edgecolor="white", lw=0.8, height=0.8)
        if fr[c] >= 0.07:
            ax.text(left + fr[c] / 2, 0, f"{100 * fr[c]:.0f}%", ha="center", va="center", fontsize=6.5, color="white" if c in (0, len(colors) - 1) else "black")
        left += fr[c]
    ax.set_xlim(0, 1); ax.axis("off")


# ---------------------------------------------------------------- R1 class maps (r, relative RMSE)
fig = plt.figure(figsize=(7.2, 8.4))
for i, c in enumerate(("HYDL", "NTAL", "NTOL")):
    p = PRI[c]; v = T[f"{c}_vs_{p}_r"].notna()
    for j, (col, fn, lab) in enumerate(((f"{c}_vs_{p}_r", cls_r, "correlation"), (f"{c}_vs_{p}_rel", cls_rel, "relative RMSE"))):
        x0, y0 = 0.02 + j * 0.49, 0.70 - i * 0.31
        ax = fig.add_axes([x0, y0, 0.46, 0.23], projection=ccrs.Robinson())
        cl = fn(T.loc[v, col].values); class_map(ax, T.loc[v, "lat"].values, T.loc[v, "lon"].values, cl, QCOL)
        ax.set_title(f"({'abcdef'[2 * i + j]}) {c} vs {DISP[p]}: {lab} (median {fmt(T.loc[v, col].median())})", loc="left", fontsize=7.8)
        bar(fig, [x0 + 0.04, y0 - 0.028, 0.38, 0.02], cl, QCOL)
fig.legend(handles=[Patch(color=QCOL[k], label=l) for k, l in enumerate(["poor (r < 0.5 | rel. RMSE > 1)", "moderate (0.5–0.7 | 0.7–1)",
                                                                           "good (0.7–0.9 | 0.5–0.7)", "very good (> 0.9 | < 0.5)"])],
           loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01), fontsize=7, frameon=False,
           title="agreement class (correlation | relative RMSE); bars: share of the 5,044 stations", title_fontsize=7.5)
fig.savefig(F / "R1_class_maps_r_relrmse.png", bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- R2 tier maps (component-specific thresholds)
TCOL = ["#d73027", "#fdae61", "#313695"]; TL = ["Poor", "Moderate", "Good"]
THR = {"HYDL": "good: r > 0.7 & rel. RMSE < 0.7; moderate: r > 0.5 & < 1", "NTAL": "good: r > 0.7 & rel. RMSE < 0.7; moderate: r > 0.5 & < 1",
       "NTOL": "good: r > 0.6 & rel. RMSE < 0.8; moderate: r > 0.4 & < 1"}
fig = plt.figure(figsize=(7.2, 8.6))
for i, c in enumerate(("HYDL", "NTAL", "NTOL")):
    ax = fig.add_axes([0.12, 0.705 - i * 0.335, 0.76, 0.245], projection=ccrs.Robinson())
    tier = T[f"{c}_tier"].map({"Poor": 0, "Moderate": 1, "Good": 2}).fillna(-1).values.astype(int)
    v = tier >= 0
    class_map(ax, T.lat.values[v], T.lon.values[v], tier[v], TCOL)
    ax.set_title(f"({'abc'[i]}) {c} vs {DISP[PRI[c]]} — {THR[c]}", loc="left", fontsize=7.8)
    bar(fig, [0.22, 0.672 - i * 0.335, 0.56, 0.02], tier[v], TCOL)
fig.legend(handles=[Patch(color=TCOL[k], label=TL[k]) for k in (2, 1, 0)], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.035), fontsize=7.5, frameon=False)
fig.savefig(F / "R2_tier_maps.png", bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- R3 signal strength
fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex="col")
for j, c in enumerate(("HYDL", "NTAL", "NTOL")):
    p = PRI[c]; q = T[[f"{c}_varratio", f"{c}_vs_{p}_r", f"{c}_vs_{p}_std_ratio"]].dropna()
    q["bin"] = pd.qcut(q[f"{c}_varratio"], 10, labels=False)
    g = q.groupby("bin"); xm = g[f"{c}_varratio"].median()
    for k, (col, lab, ref) in enumerate(((f"{c}_vs_{p}_r", "correlation r", None), (f"{c}_vs_{p}_std_ratio", "std ratio (estimate / reference)", 1))):
        ax = axs[k, j]
        ax.fill_between(xm, g[col].quantile(.25), g[col].quantile(.75), color=EST, alpha=0.2, lw=0)
        ax.plot(xm, g[col].median(), "o-", color=EST, ms=3, lw=1.3)
        if ref:
            ax.axhline(ref, color="0.5", lw=0.6, ls=":")
        ax.set_xscale("log"); ax.grid(color="0.9", lw=0.5); ax.yaxis.set_major_formatter(TF)
        if j == 0:
            ax.set_ylabel(lab)
        if k == 0:
            ax.set_title(f"({'abc'[j]}) {c} vs {DISP[p]} (Spearman {fmt(N['signal_strength'][c]['spearman_r'])})", loc="left", fontsize=7.2)
        else:
            ax.set_xlabel("reference variance / input variance")
fig.tight_layout(); fig.savefig(F / "R3_signal_strength.png"); plt.close(fig)

# ---------------------------------------------------------------- R4 time scale
B = N["bands"]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
spec = [("NTAL", [("long_gt30d", "> 30 d"), ("short_lt30d", "< 30 d")]), ("NTOL", [("long_gt30d", "> 30 d"), ("short_lt30d", "< 30 d")]),
        ("HYDL", [("seasonal", "seasonal"), ("nonseasonal", "non-seasonal")])]
for ax, (c, bands) in zip(axs, spec):
    x = np.arange(len(bands)); w = 0.36
    rv = [B[f"{c}_{b}"]["r"] for b, _ in bands]; sv = [B[f"{c}_{b}"]["std_ratio"] for b, _ in bands]; vs = [B[f"{c}_{b}"]["varshare_ref"] for b, _ in bands]
    b1 = ax.bar(x - w / 2, rv, w, color=EST, label="correlation r"); b2 = ax.bar(x + w / 2, sv, w, color="0.6", label="std ratio")
    for xi, a_, b_ in zip(x, rv, sv):
        ax.text(xi - w / 2, a_ + 0.02, fmt(a_), ha="center", fontsize=6.5); ax.text(xi + w / 2, b_ + 0.02, fmt(b_), ha="center", fontsize=6.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{l}\n({100 * v:.0f}% of ref. var.)" for (_, l), v in zip(bands, vs)], fontsize=6.8)
    ax.axhline(1, color="0.5", lw=0.6, ls=":"); ax.set_ylim(0, 1.25); ax.yaxis.set_major_formatter(TF)
    ax.set_title(f"{c} vs {DISP[PRI[c]]}", loc="left"); ax.grid(axis="y", color="0.9", lw=0.5); ax.set_axisbelow(True)
axs[0].legend(fontsize=6.5, frameon=False, loc="upper right")
fig.tight_layout(); fig.savefig(F / "R4_time_scales.png"); plt.close(fig)

# ---------------------------------------------------------------- R5 ceiling (estimate vs model vs model)
fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6))
for j, c in enumerate(("HYDL", "NTAL", "NTOL")):
    p = PRI[c]
    for k, (met, lab) in enumerate((("r", "correlation r with " + DISP[p]), ("rel", "relative RMSE w.r.t. " + DISP[p]))):
        ax = axs[k, j]
        series = [(f"estimate", T[f"{c}_vs_{p}_{met}"], EST), ("ESMGFZ\n(training)", T[f"ceil_{c}_ESMGFZ_vs_{p}_{met}"], ESM),
                  (DISP[SEC[c]], T[f"ceil_{c}_{SEC[c]}_vs_{p}_{met}"], REF2)]
        data = [s.dropna().values for _, s, _ in series]
        bp = ax.boxplot(data, widths=0.55, showfliers=False, patch_artist=True, medianprops=dict(color="white", lw=1.3))
        for b_, (_, _, col) in zip(bp["boxes"], series):
            b_.set_facecolor(col); b_.set_edgecolor(col)
        for x_, d_ in enumerate(data, 1):
            ytop = 2.1 if met == "rel" else 1.08
            ax.text(x_, min(bp["caps"][2 * (x_ - 1) + 1].get_ydata()[0], ytop), fmt(np.median(d_)), ha="center", va="bottom", fontsize=6.5)
        ax.set_xticks([1, 2, 3]); ax.set_xticklabels([s[0] for s in series], fontsize=6.6); ax.yaxis.set_major_formatter(TF)
        ax.grid(axis="y", color="0.9", lw=0.5); ax.set_axisbelow(True)
        if k == 0:
            ax.set_title(f"({'abc'[j]}) {c}", loc="left")
        ax.set_ylabel(lab, fontsize=7)
        ax.set_ylim(top=2.35 if met == "rel" else 1.15)
        if met == "rel":
            ax.set_ylim(bottom=0)
fig.tight_layout(); fig.savefig(F / "R5_reference_ceiling.png"); plt.close(fig)

# ---------------------------------------------------------------- R6 coverage
CB = pd.read_csv(D / "coverage_amplitude_bins.csv")
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
for ax, c in zip(axs, ("HYDL", "NTAL", "NTOL")):
    for run, col, mk in (("NGL", EST, "o"), ("IGS", "0.3", "s")):
        q = CB[(CB.run == run) & (CB.component == c)]
        xs = [float(s.split(",")[0][1:]) + 0.1 for s in q.coverage_bin]
        ax.plot(xs, q.median_std_ratio, marker=mk, color=col, lw=1.2, ms=3.5, label=f"{run} ({'5,044' if run == 'NGL' else '629'} stations)")
    ax.axhline(1, color="0.5", lw=0.6, ls=":"); ax.set_xlabel("observed fraction of window")
    ax.set_title(f"{c} vs {DISP[PRI[c]]}", loc="left"); ax.grid(color="0.9", lw=0.5); ax.yaxis.set_major_formatter(TF); ax.xaxis.set_major_formatter(TF)
axs[0].set_ylabel("median std ratio (estimate / reference)"); axs[0].legend(fontsize=6.5, frameon=False)
fig.tight_layout(); fig.savefig(F / "R6_coverage_amplitude.png"); plt.close(fig)

# ---------------------------------------------------------------- R7 latitude profile
fig, ax = plt.subplots(figsize=(7.2, 2.8))
edges = np.arange(-60, 81, 10)
for c, col in (("HYDL", "#0072B2"), ("NTAL", EST), ("NTOL", "#009E73")):
    p = PRI[c]; b = pd.cut(T.lat, edges); g = T.groupby(b, observed=True)[f"{c}_vs_{p}_r"]
    med, n = g.median(), g.size(); ok = n >= 15
    ax.plot(np.array([iv.mid for iv in med.index])[ok.values], med.values[ok.values], "o-", color=col, ms=3.5, lw=1.4, label=f"{c} vs {DISP[p]}")
ax.set_xlabel("latitude (10° bands with ≥ 15 stations)"); ax.set_ylabel("median correlation r"); ax.grid(color="0.9", lw=0.5)
ax.legend(fontsize=7, frameon=False, ncol=3); ax.yaxis.set_major_formatter(TF)
fig.tight_layout(); fig.savefig(F / "R7_latitude_profile.png"); plt.close(fig)

# ---------------------------------------------------------------- R8 NGL vs IGS
ig = pd.read_csv(r"G:\Focus_Meeting\igs_real_gnss\igs_stats.csv").set_index("station")
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
for ax, (c, key) in zip(axs, (("HYDL", "HYDL_vs_MERRA2"), ("NTAL", "NTAL_vs_ERA5_IB"), ("NTOL", "NTOL_vs_ECCO2"))):
    a = T.set_index("station")[f"{c}_vs_{PRI[c]}_r"]; b = ig[f"{key}_corr"]
    s = a.index.intersection(b.dropna().index)
    ax.scatter(a[s], b[s], s=4, color="0.3", alpha=0.6, edgecolors="none"); ax.plot([-0.5, 1], [-0.5, 1], color=EST, lw=0.8)
    cc = N["ngl_vs_igs"][c]
    ax.set_title(f"{c}: median NGL {fmt(cc['median_r_ngl'])}, IGS {fmt(cc['median_r_igs'])}", loc="left", fontsize=7.6)
    ax.set_xlabel("r, NGL input"); ax.set_xlim(-0.4, 1); ax.set_ylim(-0.4, 1); ax.grid(color="0.9", lw=0.5)
    ax.xaxis.set_major_formatter(TF); ax.yaxis.set_major_formatter(TF)
axs[0].set_ylabel("r, IGS combined input")
fig.tight_layout(); fig.savefig(F / "R8_ngl_vs_igs.png"); plt.close(fig)
print("figures done")

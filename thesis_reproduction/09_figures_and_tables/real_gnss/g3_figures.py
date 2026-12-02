r"""
g3_figures.py -- figures for the GRACE/GRACE-FO part of Sect. 4.5 (PNG only, 300 dpi).
Fig08_grace_maps.png      : (a) annual amplitude of GRACE-derived HYDL displacement (CSR, land, ice sheets excluded);
                            (b) detrended monthly r, network HYDL estimate vs GRACE; (c) same for MERRA-2 vs GRACE
Fig09_grace_comparison.png: (a-c) monthly series at the three HYDL representative stations of Fig. 7;
                            (d-f) station distributions of detrended r, non-seasonal r and annual amplitude ratio
FigC1_verification_eost.png: CSR land+ocean loading vs EOST GRACE loading (CF), continental vs island stations
Colours follow Fig. 7: network estimate orange (#D55E00), MERRA-2 reference black; GRACE blue (#0072B2).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

D = Path(r"G:\Thesis\GRACE_integration\data"); F = Path(r"G:\Thesis\GRACE_integration\figures"); F.mkdir(exist_ok=True)
EST, REF, GRA, ESM, GNS = "#D55E00", "black", "#0072B2", "#009E73", "0.55"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "savefig.dpi": 300, "font.family": "DejaVu Sans"})

R = pd.read_csv(D / "station_metrics_igs629.csv")
M = np.load(D / "monthly_series_igs629.npz", allow_pickle=True)
stations = list(M["stations"]); tC = pd.DatetimeIndex(M["time"])


def sel(x, y):
    return R[(R.x == x) & (R.y == y)].set_index("station")


nn, me, es, gn = sel("NN_HYDL", "CSR_land_noice"), sel("MERRA2", "CSR_land_noice"), sel("ESMGFZ", "CSR_land_noice"), sel("GNSS", "CSR_total")


from matplotlib.ticker import FuncFormatter
TF = FuncFormatter(lambda v, _: (f"{v:.2f}".rstrip("0").rstrip(".") if abs(v) > 1e-12 else "0").replace("-", "−"))


def fmt(v):
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


# ------------------------------------------------------------------ Fig. 8 maps
# Agreement classes use the HYDL thresholds of Sect. 4.5.1 (r 0.5/0.7; relative RMSE 1/0.7), plus a "very good"
# class (r > 0.9; relative RMSE < 0.5). The same colour means the same quality in all four agreement panels.
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

ST_ = R.drop_duplicates("station").set_index("station")
QCOL = ["#d73027", "#fdae61", "#74add1", "#313695"]                 # poor, moderate, good, very good
QLAB = ["poor", "moderate", "good", "very good"]
R_EDGES, R_LAB = [-np.inf, 0.5, 0.7, 0.9, np.inf], ["< 0.5", "0.5–0.7", "0.7–0.9", "> 0.9"]
E_EDGES, E_LAB = [np.inf, 1.0, 0.7, 0.5, -np.inf], ["> 1", "0.7–1", "0.5–0.7", "< 0.5"]
ACOL = ["#d9f0a3", "#addd8e", "#78c679", "#31a354", "#006837"]        # amplitude classes (greens)
A_EDGES, A_LAB = [0, 1, 2, 4, 8, np.inf], ["< 1", "1–2", "2–4", "4–8", "> 8"]


def classify(v, edges, decreasing=False):
    v = np.asarray(v, float)
    if decreasing:                                                  # relative RMSE: small = good
        return np.select([v > edges[1], v > edges[2], v > edges[3]], [0, 1, 2], 3)
    return np.clip(np.digitize(v, edges[1:-1]), 0, len(edges) - 2)


def class_map(ax, val, cls, colors):
    ax.set_global(); ax.add_feature(cfeature.LAND, facecolor="0.9", edgecolor="none"); ax.coastlines(lw=0.25, color="0.55")
    q = ST_.loc[val.index]
    isl = q.island.values.astype(bool)
    for c in range(len(colors)):                                    # best class first, worst on top
        for m_, mk, sz in ((~isl, "o", 9), (isl, "^", 13)):
            ii = np.nonzero((cls == c) & m_)[0]
            ax.scatter(q.lon.values[ii], q.lat.values[ii], s=sz, marker=mk, color=colors[c], transform=ccrs.PlateCarree(),
                       edgecolors="0.15", linewidths=0.2, zorder=3 + (len(colors) - c))


def class_bar(fig, rect, cls, colors, n_cls):
    ax = fig.add_axes(rect)
    frac = np.array([(cls == c).mean() for c in range(n_cls)])
    left = 0
    for c in range(n_cls):
        ax.barh(0, frac[c], left=left, color=colors[c], edgecolor="white", linewidth=0.8, height=0.8)
        if frac[c] >= 0.07:
            ax.text(left + frac[c] / 2, 0, f"{100 * frac[c]:.0f}%", ha="center", va="center", fontsize=6.5,
                    color="white" if c in (0, 3) else "black")
        left += frac[c]
    ax.set_xlim(0, 1); ax.set_ylim(-0.5, 0.5); ax.axis("off")


fig = plt.figure(figsize=(7.2, 8.2))
proj = ccrs.Robinson()
# (a) GRACE annual amplitude
ax = fig.add_axes([0.13, 0.69, 0.58, 0.29], projection=proj)
acl = classify(nn.amp_annual_y.values, A_EDGES)
class_map(ax, nn.amp_annual_y, len(ACOL) - 1 - acl, ACOL[::-1])     # draw small amplitudes on top
ax.set_title(f"(a) Signal: annual amplitude of GRACE HYDL ({len(nn)} stations)", loc="left", fontsize=8.2)
ax.legend(handles=[Patch(color=ACOL[k], label=A_LAB[k]) for k in range(5)], title="mm", fontsize=7, title_fontsize=7.5,
          loc="center left", bbox_to_anchor=(1.03, 0.5), frameon=False)
# (b-e) agreement
cols = [("HYDL estimate vs GRACE", nn), ("MERRA-2 vs GRACE", me)]
rows = [("r_detr", "Correlation", R_EDGES, R_LAB, False), ("rel_rmse_detr", "Relative RMSE", E_EDGES, E_LAB, True)]
letters = iter("bcde")
for ri, (col, rname, edges, labs, dec) in enumerate(rows):
    y0 = 0.43 - ri * 0.355
    for ci, (cname, S) in enumerate(cols):
        x0 = 0.03 + ci * 0.475
        ax = fig.add_axes([x0, y0, 0.45, 0.235], projection=proj)
        cls = classify(S[col].values, edges, decreasing=dec)
        class_map(ax, S[col], cls, QCOL)
        ax.set_title(f"({next(letters)}) {rname}: {cname}", loc="left", fontsize=8)
        class_bar(fig, [x0 + 0.04, y0 - 0.03, 0.37, 0.022], cls, QCOL, 4)
    fig.legend(handles=[Patch(color=QCOL[k], label=f"{QLAB[k]} ({labs[k]})") for k in range(4)],
               loc="lower center", bbox_to_anchor=(0.5, y0 - 0.075), ncol=4, fontsize=7, frameon=False,
               title=("correlation r" if ri == 0 else "relative RMSE") + " with GRACE HYDL", title_fontsize=7.5)
fig.legend(handles=[Line2D([], [], marker="o", ls="", color="0.5", label="continental station"),
                    Line2D([], [], marker="^", ls="", color="0.5", label="island station (no land\ncell within ±1°)")],
           loc="upper left", bbox_to_anchor=(0.74, 0.755), ncol=1, fontsize=7, frameon=False)
fig.savefig(F / "Fig08_grace_maps.png", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ Fig. 9 series + distributions
ex = pd.read_csv(r"G:\Focus_Meeting\igs_real_gnss\igs_tier_examples.csv")
ex = [(f"{s}: {c.lower()} HYDL station of Fig. 8", s) for c, s in ex[ex.component == "HYDL"][["cls", "station"]].values.tolist()]
# added station: largest GRACE signal (detrended std) among the stations where the estimate agrees better with GRACE
# than MERRA-2 does in both the correlation and the relative RMSE
better = nn.index[(nn.r_detr > me.loc[nn.index].r_detr) & (nn.rel_rmse_detr < me.loc[nn.index].rel_rmse_detr)]
sta_b = nn.loc[better].std_y_detr.idxmax()
ex.append((f"{sta_b}: southern Amazon", sta_b))
print("added Fig. 9 station:", sta_b, "of", len(better), "stations where the estimate beats MERRA-2 in r and rel. RMSE")
fig = plt.figure(figsize=(7.2, 9.6))
for k, (cls, sta) in enumerate(ex):
    ax = fig.add_axes([0.08, 0.815 - k * 0.165, 0.9, 0.115])
    i = stations.index(sta)
    g, n, m = M["CSR_land_noice"][i], M["NN_HYDL"][i], M["MERRA2"][i]
    ok = np.isfinite(g) & np.isfinite(n) & np.isfinite(m)
    def dt(v):
        ty = tC[ok].year + tC[ok].dayofyear / 365.25
        v = v[ok] - v[ok].mean(); return v - np.polyval(np.polyfit(ty, v, 1), ty)
    for v, c, lw, lab in ((dt(g), GRA, 1.3, "GRACE HYDL (CSR)"), (dt(m), REF, 0.9, "MERRA-2 (EOST)"), (dt(n), EST, 1.1, "Patch-based Transformer estimate")):
        tt = tC[ok]; vv = v.copy().astype(float)
        brk = np.r_[False, np.diff(tt.values).astype("timedelta64[D]").astype(int) > 70]
        tt2 = np.insert(tt.values.astype("datetime64[ns]"), np.nonzero(brk)[0], np.datetime64("NaT")); vv2 = np.insert(vv, np.nonzero(brk)[0], np.nan)
        ax.plot(tt2, vv2, color=c, lw=lw, marker="o", ms=1.4, label=lab)
    s1, s2 = nn.loc[sta], me.loc[sta]
    ax.set_title(f"({'abcd'[k]}) {cls}", loc="left", fontsize=7.6)
    ax.set_title(f"vs GRACE:  estimate r {fmt(s1.r_detr)}, rel. RMSE {fmt(s1.rel_rmse_detr)}  |  MERRA-2 r {fmt(s2.r_detr)}, rel. RMSE {fmt(s2.rel_rmse_detr)}",
                 loc="right", fontsize=6.8, color="0.25")
    ax.set_ylabel("mm"); ax.grid(color="0.9", lw=0.5); ax.set_axisbelow(True); ax.yaxis.set_major_formatter(TF)
    ax.set_xlim(pd.Timestamp("2002-01-01"), pd.Timestamp("2023-01-31"))
    if k == 0:
        ax.legend(ncol=3, loc="lower left", frameon=False, bbox_to_anchor=(0, 1.16))
com = nn.index.intersection(me.index).intersection(es.index).intersection(gn.index)
groups = [("Estimate", nn, EST), ("MERRA-2", me, REF), ("ESMGFZ", es, ESM), ("GNSS*", gn, GNS)]
for j, (col, lab, ref) in enumerate([("r_detr", "(e) detrended r", None), ("r_nonseasonal", "(f) non-seasonal r", None),
                                     ("amp_ratio_annual", "(g) annual amplitude ratio", 1.0)]):
    ax = fig.add_axes([0.08 + j * 0.315, 0.12, 0.25, 0.13])
    data = [g_.loc[com, col].values for _, g_, _ in groups]
    bp = ax.boxplot(data, widths=0.55, showfliers=False, patch_artist=True, medianprops=dict(color="white", lw=1.4))
    for b, (_, _, c) in zip(bp["boxes"], groups):
        b.set_facecolor(c); b.set_edgecolor(c)
    for w in bp["whiskers"] + bp["caps"]:
        w.set_color("0.4")
    ax.set_xticks(range(1, 5)); ax.set_xticklabels([g[0] for g in groups], fontsize=7)
    ax.set_title(lab, loc="left")
    if ref is not None:
        ax.axhline(ref, color="0.5", lw=0.6, ls=":")
    if col == "amp_ratio_annual":
        ax.set_yscale("log"); ax.set_yticks([0.1, 0.25, 0.5, 1, 2, 4]); ax.set_yticklabels(["0.1", "0.25", "0.5", "1", "2", "4"])
        ax.minorticks_off(); ax.set_ylim(0.04, 8)
    else:
        ax.yaxis.set_major_formatter(TF); ax.set_ylim(top=1.12)
    for x_, d_ in enumerate(data, 1):                               # median value above each box
        q75, med = np.nanpercentile(d_, 75), np.nanmedian(d_)
        whisk = bp["caps"][2 * (x_ - 1) + 1].get_ydata()[0]
        ax.text(x_, whisk * (1.12 if col == "amp_ratio_annual" else 1) + (0 if col == "amp_ratio_annual" else 0.025),
                fmt(med), ha="center", va="bottom", fontsize=6.5, color="0.15")
    ax.grid(axis="y", color="0.9", lw=0.5); ax.set_axisbelow(True)
fig.text(0.08, 0.065, f"(e–g): {len(com)} stations common to all four comparisons; boxes 25th–75th percentile, whiskers 1.5 IQR. "
         "Each series vs GRACE; *GNSS input vs the land + ocean load.", fontsize=6.5, color="0.3")
fig.savefig(F / "Fig09_grace_comparison.png", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ Fig. C1 verification
V = pd.read_csv(D / "verification_vs_EOST_GRACE_igs629.csv")
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3))
for ax, col, lab in zip(axs, ["r_detr", "rmse_detr_mm", "amp_ratio_annual"], ["detrended r", "RMS difference (mm)", "annual amplitude ratio"]):
    for var, c, ls in (("CSR_land", "0.55", "--"), ("CSR_total", GRA, "-")):
        for isl, lw in ((False, 1.4), (True, 0.9)):
            v = np.sort(V[(V.variant == var) & (V.island == isl)][col].dropna().values)
            ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=c, ls=ls, lw=lw,
                    label=f"{'land + ocean' if var == 'CSR_total' else 'land only'}, {'island' if isl else 'continental'} ({len(v)})")
    ax.set_xlabel(lab); ax.grid(color="0.9", lw=0.5); ax.yaxis.set_major_formatter(TF)
    if col != "amp_ratio_annual":
        ax.xaxis.set_major_formatter(TF)
axs[0].set_ylabel("cumulative fraction of stations"); axs[2].set_xscale("log"); axs[2].set_xticks([0.1, 0.25, 0.5, 1, 2, 5, 10]); axs[2].set_xticklabels(["0.1", "0.25", "0.5", "1", "2", "5", "10"]); axs[2].minorticks_off()
axs[0].legend(fontsize=6, frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(F / "FigC1_verification_eost.png"); plt.close(fig)
print("figures written to", F)

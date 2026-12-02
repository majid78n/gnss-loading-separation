r"""
make_fig_noise_parameters.py -- figure of the stochastic properties of the loading-subtracted GNSS residuals
and the parameters adopted for the synthetic noise.

Input : G:\Focus_Meeting\noise_fraction\station_noise_parameters.csv  (output of noise_fraction.py, REML
        white + power-law fit per station)
Output: G:\Thesis\Paper\figures\Fig_noise_parameters.{png,pdf}

Panels
  (a) spectral index kappa per station (map)
  (b) white-noise fraction of the total variance for an 8,401-day record per station (map)
  (c) histogram of kappa (land stations) with the adopted value (-0.77) and the REML median
  (d) histogram of the white-noise fraction (land stations) with the white share realised in the synthetic
      noise (0.2 * sigma_d^2 / sigma_realised^2, sigma_d = 5.13 mm, sigma_realised = 6.30 mm) and the REML median
Style follows Fig1_data_overview (Robinson, Blues, panel titles top-left, horizontal colour bars, 300 dpi).
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import LinearSegmentedColormap


def trunc(name, lo=0.25, hi=1.0):
    c = plt.get_cmap(name)
    return LinearSegmentedColormap.from_list(f"{name}_t", c(np.linspace(lo, hi, 256)))


def num(v):
    return f"{v:.2f}".replace("-", "−")

IN = Path(r"G:\Focus_Meeting\noise_fraction\station_noise_parameters.csv")
OUT = Path(r"G:\Thesis\Paper\figures")
KAPPA_ADOPTED = -0.77
SIGMA_D, SIGMA_REAL, PHI_W = 5.13, 6.30, 0.2
WF_SYNTH = PHI_W * SIGMA_D ** 2 / SIGMA_REAL ** 2          # white share of total variance in the synthetic noise

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.titlelocation": "left"})

st = pd.read_csv(IN)
st = st[st.status.eq("ok") if "status" in st else slice(None)]
st = st.dropna(subset=["kappa", "white_fraction_8401"])
land = st[st.on_land.astype(bool)]
print(f"stations fitted: {len(st)}, on land: {len(land)}")

fig = plt.figure(figsize=(11, 7.6))
gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=0.22, wspace=0.14)


def world(ax):
    ax.set_global()
    ax.add_feature(cfeature.LAND, facecolor="#eeeeee", zorder=0)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.4, edgecolor="0.3", zorder=1)


def station_map(pos, col, cmap, vmin, vmax, label, title, extend):
    ax = fig.add_subplot(pos, projection=ccrs.Robinson())
    world(ax)
    d = st.sort_values(col)
    sc = ax.scatter(d.longitude, d.latitude, c=d[col], s=3, cmap=cmap, vmin=vmin, vmax=vmax,
                    transform=ccrs.PlateCarree(), zorder=2, linewidths=0)
    cb = fig.colorbar(sc, ax=ax, orientation="horizontal", shrink=0.55, pad=0.04, extend=extend)
    cb.set_label(label)
    ax.set_title(title)


station_map(gs[0, 0], "kappa", trunc("Blues").reversed(), -1.5, 0.0, r"Spectral index $\kappa$",
            f"(a) Spectral index (n = {len(st):,})", "min")
station_map(gs[0, 1], "white_fraction_8401", trunc("Blues"), 0.0, 0.6, "White-noise fraction of total variance",
            f"(b) White-noise fraction (n = {len(st):,})", "max")


def hist(pos, vals, bins, adopted, adopted_label, xlabel, title, legend_loc, xlim):
    ax = fig.add_subplot(pos)
    cnt, _, _ = ax.hist(vals, bins=bins, color="#6baed6", edgecolor="white", linewidth=0.4)
    ax.set_ylim(0, 1.3 * cnt.max())
    med = np.median(vals)
    ax.axvline(med, color="#08306b", lw=1.6, label=f"Residual median ({num(med)})")
    ax.axvline(adopted, color="#cb181d", lw=1.6, ls="--", label=f"{adopted_label} ({num(adopted)})")
    ax.set_xlabel(xlabel); ax.set_ylabel("Number of land stations")
    ax.set_title(title); ax.set_xlim(*xlim)
    ax.set_xticks(np.linspace(xlim[0], xlim[1], 5))
    ax.legend(frameon=True, framealpha=0.9, edgecolor="none", fontsize=9, loc=legend_loc)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


hist(gs[1, 0], land.kappa.values, np.linspace(-2.0, 0.0, 41), KAPPA_ADOPTED, "Synthetic noise",
     r"Spectral index $\kappa$", "(c) Spectral index, land stations", "upper left", (-2.0, 0.0))
hist(gs[1, 1], land.white_fraction_8401.values, np.linspace(0.0, 1.0, 41), WF_SYNTH, "Synthetic noise",
     "White-noise fraction of total variance", "(d) White-noise fraction, land stations", "upper right", (0.0, 1.0))

for ext in ("png", "pdf"):
    fig.savefig(OUT / f"Fig_noise_parameters.{ext}", dpi=300, bbox_inches="tight")
print("medians (land):", land[["kappa", "white_fraction_8401", "white_fraction", "sigma_total_mm",
                               "sigma_WN_mm", "sigma_PL_mm", "p_drive"]].median().round(3).to_dict())
print(f"synthetic white share of total variance: {WF_SYNTH:.3f}")
print("->", OUT / "Fig_noise_parameters.png")

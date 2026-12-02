r"""
make_fig_noise_maps.py -- two-panel map of the stochastic properties of the loading-subtracted GNSS residuals.

Input : G:\Focus_Meeting\noise_fraction\station_noise_parameters.csv  (noise_fraction.py, REML white + power-law fit)
Output: G:\Thesis\Paper\figures\Fig_noise_maps.{png,pdf}
  (a) spectral index kappa per station
  (b) white-noise fraction of the total variance for an 8,401-day record per station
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
from matplotlib.colors import LinearSegmentedColormap
import cartopy.crs as ccrs
import cartopy.feature as cfeature

IN = Path(r"G:\Focus_Meeting\noise_fraction\station_noise_parameters.csv")
OUT = Path(r"G:\Thesis\Paper\figures")
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.titlelocation": "left"})


def trunc(name, lo=0.25, hi=1.0):
    c = plt.get_cmap(name)
    return LinearSegmentedColormap.from_list(f"{name}_t", c(np.linspace(lo, hi, 256)))


st = pd.read_csv(IN)
st = st[st.status.eq("ok")].dropna(subset=["kappa", "white_fraction_8401"])
print(f"stations: {len(st)}")

fig = plt.figure(figsize=(11, 3.9))
gs = fig.add_gridspec(1, 2, wspace=0.08)


def station_map(pos, col, cmap, vmin, vmax, label, title, extend):
    ax = fig.add_subplot(pos, projection=ccrs.Robinson())
    ax.set_global()
    ax.add_feature(cfeature.LAND, facecolor="#eeeeee", zorder=0)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.4, edgecolor="0.3", zorder=1)
    d = st.sort_values(col)
    sc = ax.scatter(d.longitude, d.latitude, c=d[col], s=3, cmap=cmap, vmin=vmin, vmax=vmax,
                    transform=ccrs.PlateCarree(), zorder=2, linewidths=0)
    cb = fig.colorbar(sc, ax=ax, orientation="horizontal", shrink=0.55, pad=0.04, extend=extend)
    cb.set_label(label)
    ax.set_title(title)


station_map(gs[0, 0], "kappa", trunc("Blues").reversed(), -1.5, 0.0, r"Spectral index $\kappa$",
            "(a) Spectral index", "min")
station_map(gs[0, 1], "white_fraction_8401", trunc("Blues"), 0.0, 0.6, "White-noise fraction of total variance",
            "(b) White-noise fraction", "max")

for ext in ("png", "pdf"):
    fig.savefig(OUT / f"Fig_noise_maps.{ext}", dpi=300, bbox_inches="tight")
print("->", OUT / "Fig_noise_maps.png")

r"""
run_real_gnss_final_merra2.py -- apply the FINAL closed-loop PatchFormer
(G:\ESMGFZ\Closed-loop Results\patchformer_land_4src_direct_noise_8k2k\best_patchformer_land_4src_direct_noise_8k2k.pt;
patch 32, d_model 128, 4 layers, 4 heads, d_ff 256, 4 outputs NTAL/NTOL/HYDL/noise) to all real GNSS stations and
draw the HYDL quality-tier map against MERRA-2 only.

Inference and statistics are those of run_real_gnss_separation_2models.py (imported as rr):
  input  = GNSS Up (mm), centred and divided by its std over the observed days, gap days = station mean
           (the per-cell normalisation of the training notebook, Eqs. 11-12); full 8,401-day series, no shift;
  stats  = over days where prediction and MERRA-2 both exist (>= 30), both de-meaned:
           corr = Pearson r, RMS = rms(pred - ref) [mm], relative RMSE = RMS / std(ref).
Tiers (as plot_hydl_quality_tiers_uniform.py):
  Good     : corr > 0.7 AND relative RMSE < 0.7
  Moderate : corr > 0.5 AND relative RMSE < 1.0   (and not Good)
  Poor     : everything else
Outputs (G:\Focus_Meeting\PatchFormer_Real_GNSS\final_8k2k):
  final_8k2k_HYDL_vs_MERRA2_stats.csv, hydl_quality_tiers_vs_MERRA2.png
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

import run_real_gnss_separation_2models as rr

NAME = "final_8k2k"
CKPT = Path(r"G:\ESMGFZ\Closed-loop Results\patchformer_land_4src_direct_noise_8k2k"
            r"\best_patchformer_land_4src_direct_noise_8k2k.pt")
OUT = rr.OUT / NAME
REF = "MERRA2"
TCOL = {"Good": "#1a9850", "Moderate": "#fee08b", "Poor": "#d73027"}


def tiers(c, r):
    good = (c > 0.7) & (r < 0.7)
    mod = ~good & (c > 0.5) & (r < 1.0)
    return np.where(good, "Good", np.where(mod, "Moderate", "Poor"))


def run_stats():
    D = rr.load_data()
    eost = rr.load_eost_refs(D)                                   # (S, 3, T): ERA5, GLDAS2, MERRA2 HYDL-Up, mm
    k = [r for r, _ in rr.EOST].index(REF)
    spec = dict(kind="grid", ckpt=CKPT, n_src=4)
    print(f"[model] {CKPT.name} on {rr.DEV}", flush=True)
    P = rr.separate(spec, D)                                      # (S, 4, T) mm, NaN on gap days
    n, corr, rms, rel = rr.stats_vs(P[:, 2], eost[:, k])
    t = pd.DataFrame({"station": D["stations"], "lat": D["lat"], "lon": D["lon"],
                      f"HYDL_vs_{REF}_n": n, f"HYDL_vs_{REF}_corr": corr,
                      f"HYDL_vs_{REF}_rms_mm": rms, f"HYDL_vs_{REF}_rel_rmse": rel})
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / f"{NAME}_HYDL_vs_{REF}_stats.csv", index=False)
    return t


def plot(t):
    v = t[f"HYDL_vs_{REF}_corr"].notna() & t[f"HYDL_vs_{REF}_rel_rmse"].notna()
    t = t[v].reset_index(drop=True)
    n = len(t)
    tier = tiers(t[f"HYDL_vs_{REF}_corr"].values, t[f"HYDL_vs_{REF}_rel_rmse"].values)
    counts = {k: int((tier == k).sum()) for k in TCOL}
    print(f"[tiers] {n} stations with >= {rr.MIN_OVERLAP_N} common days ({int((~v).sum())} excluded):", counts)
    print(f"[medians] corr {t[f'HYDL_vs_{REF}_corr'].median():.3f}, "
          f"rel. RMSE {t[f'HYDL_vs_{REF}_rel_rmse'].median():.3f}, RMS {t[f'HYDL_vs_{REF}_rms_mm'].median():.2f} mm")

    fig = plt.figure(figsize=(17, 10))
    ax = fig.add_axes([0.02, 0.08, 0.96, 0.84], projection=ccrs.Robinson())
    ax.set_global()
    ax.add_feature(cfeature.OCEAN, facecolor="#d6e6f0")
    ax.add_feature(cfeature.LAND, facecolor="#ececec")
    ax.add_feature(cfeature.COASTLINE, linewidth=0.4)
    ax.add_feature(cfeature.BORDERS, linewidth=0.2, edgecolor="0.6")
    for k in ("Poor", "Moderate", "Good"):
        s = tier == k
        ax.scatter(t.lon[s], t.lat[s], s=12, c=TCOL[k], edgecolors="none", alpha=0.85, transform=ccrs.PlateCarree(),
                   label=f"{k} (n={counts[k]})", zorder=3)
    ax.legend(title="Quality tier", loc="lower left", fontsize=10, title_fontsize=11, framealpha=0.9)
    ax.set_title(f"HYDL predicted by PatchFormer (final model) vs MERRA-2: model quality tiers ({n:,} stations)\n"
                 "Good: corr>0.7 & rel_rmse<0.7   |   Moderate: corr>0.5 & rel_rmse<1.0   |   Poor: rest", fontsize=13)

    tab = fig.add_axes([0.56, 0.03, 0.4, 0.1])
    tab.axis("off")
    cell = [["MERRA2"] + [f"{counts[k]} ({100 * counts[k] / n:.1f}%)" for k in TCOL]]
    tb = tab.table(cellText=cell, colLabels=["Reference", "Good", "Moderate", "Poor"], loc="center", cellLoc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(12); tb.scale(1, 1.8)
    for j, (k, c) in enumerate([("Reference", "#1f5f7f")] + list(TCOL.items())):
        tb[0, j].set_facecolor(c)
        tb[0, j].set_text_props(color="white" if k in ("Reference", "Good", "Poor") else "black", fontweight="bold")
    for j in range(4):
        tb[1, j].set_facecolor("#e8eef3")
        tb[1, j].set_text_props(fontweight="bold")
    fig.savefig(OUT / f"hydl_quality_tiers_vs_{REF}.png", dpi=150)
    plt.close(fig)
    print("->", OUT / f"hydl_quality_tiers_vs_{REF}.png")


if __name__ == "__main__":
    import sys
    f = OUT / f"{NAME}_HYDL_vs_{REF}_stats.csv"
    plot(pd.read_csv(f) if "plot" in sys.argv and f.exists() else run_stats())

r"""
run_real_gnss_final_ntal_ntol.py -- NTAL and NTOL quality-tier maps for the FINAL closed-loop PatchFormer
(best_patchformer_land_4src_direct_noise_8k2k.pt) on all real GNSS stations, against the independent loading models
on disk (no MERRA-2 atmospheric loading is available):

  NTAL : ATMIB, ERA5_TUGO, ERA5_IB      (G:\ESMGFZ\EOST\NTAL\<DS>)
  NTOL : ECCO2, GLORYS                  (G:\ESMGFZ\EOST\NTOL\<DS>; GLORYS ends 2013-12)

Inference, statistics and tiers as run_real_gnss_final_merra2.py (one map per reference; the table lists all
references of the component). The stats file also holds HYDL vs ERA5, GLDAS2 and MERRA2 (Table 5); maps and the
medians table are drawn by plot_real_gnss_maps.py. Reference files are read as in compare_ntal_ntol_eost_134.py (Up column, MJD floored
to the day, the file with the largest overlap per station) and cached per dataset.
Outputs (G:\Focus_Meeting\PatchFormer_Real_GNSS\final_8k2k):
  final_8k2k_NTAL_NTOL_stats.csv, <COMP>_quality_tiers_vs_<DS>.png, refs_cache_<COMP>_<DS>.npz
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

import run_real_gnss_separation_2models as rr
import compare_ntal_ntol_eost_134 as ce
from run_real_gnss_final_merra2 import CKPT, NAME, OUT, TCOL, tiers

CH = {"NTAL": 0, "NTOL": 1}


def load_refs(comp, ds, folder, pattern, D):
    # (S, T) Up loading in mm on the GNSS calendar, NaN where missing; cached after the first read.
    cache = OUT / f"refs_cache_{comp}_{ds}.npz"
    if cache.exists():
        c = np.load(cache)
        if np.array_equal(c["stations"], D["stations"]):
            return c["ref"]
    S, T = D["mask"].shape
    ref = np.full((S, T), np.nan, np.float32)
    pos = pd.Series(np.arange(T), index=D["time"])
    for i, sta in enumerate(D["stations"]):
        s, _ = ce.best_eost(sta, folder, pattern, D["time"][D["mask"][i]])
        if s is not None:
            idx = pos.reindex(s.index).values
            ok = ~np.isnan(idx)
            ref[i, idx[ok].astype(int)] = s.values[ok]
        if i % 1000 == 0:
            print(f"  [refs {comp} {ds}] {i}/{S}", flush=True)
    np.savez_compressed(cache, ref=ref, stations=D["stations"])
    return ref


def run_stats():
    D = rr.load_data()
    print(f"[model] {CKPT.name} on {rr.DEV}", flush=True)
    P = rr.separate(dict(kind="grid", ckpt=CKPT, n_src=4), D)          # (S, 4, T) mm, NaN on gap days
    t = pd.DataFrame({"station": D["stations"], "lat": D["lat"], "lon": D["lon"]})
    eost = rr.load_eost_refs(D)                                         # HYDL: ERA5, GLDAS2, MERRA2 (cached)
    for k, (ds, _) in enumerate(rr.EOST):
        n, corr, rms, rel = rr.stats_vs(P[:, 2], eost[:, k])
        key = f"HYDL_vs_{ds}"
        t[f"{key}_n"], t[f"{key}_corr"], t[f"{key}_rms_mm"], t[f"{key}_rel_rmse"] = n, corr, rms, rel
        print(f"[stats] {key}: median corr {np.nanmedian(corr):.3f}, rel. RMSE {np.nanmedian(rel):.3f}", flush=True)
    for comp, refs in ce.REFS.items():
        for ds, folder, pattern in refs:
            n, corr, rms, rel = rr.stats_vs(P[:, CH[comp]], load_refs(comp, ds, folder, pattern, D))
            k = f"{comp}_vs_{ds}"
            t[f"{k}_n"], t[f"{k}_corr"], t[f"{k}_rms_mm"], t[f"{k}_rel_rmse"] = n, corr, rms, rel
            print(f"[stats] {k}: {int(np.isfinite(corr).sum())} stations, median corr {np.nanmedian(corr):.3f}, "
                  f"rel. RMSE {np.nanmedian(rel):.3f}, RMS {np.nanmedian(rms):.2f} mm", flush=True)
    t.to_csv(OUT / f"{NAME}_NTAL_NTOL_stats.csv", index=False)
    return t


def counts_for(t, k):
    v = t[f"{k}_corr"].notna() & t[f"{k}_rel_rmse"].notna()
    tr = tiers(t.loc[v, f"{k}_corr"].values, t.loc[v, f"{k}_rel_rmse"].values)
    return v, tr, {c: int((tr == c).sum()) for c in TCOL}


def tier_map(t, comp, ds):
    k = f"{comp}_vs_{ds}"
    v, tier, counts = counts_for(t, k)
    s_ = t[v].reset_index(drop=True)
    n = len(s_)
    fig = plt.figure(figsize=(17, 10))
    ax = fig.add_axes([0.02, 0.08, 0.96, 0.84], projection=ccrs.Robinson())
    ax.set_global()
    ax.add_feature(cfeature.OCEAN, facecolor="#d6e6f0")
    ax.add_feature(cfeature.LAND, facecolor="#ececec")
    ax.add_feature(cfeature.COASTLINE, linewidth=0.4)
    ax.add_feature(cfeature.BORDERS, linewidth=0.2, edgecolor="0.6")
    for c in ("Poor", "Moderate", "Good"):
        s = tier == c
        ax.scatter(s_.lon[s], s_.lat[s], s=12, c=TCOL[c], edgecolors="none", alpha=0.85, transform=ccrs.PlateCarree(),
                   label=f"{c} (n={counts[c]})", zorder=3)
    ax.legend(title="Quality tier", loc="lower left", fontsize=10, title_fontsize=11, framealpha=0.9)
    ax.set_title(f"{comp} predicted by PatchFormer (final model) vs {ds}: model quality tiers ({n:,} stations)\n"
                 "Good: corr>0.7 & rel_rmse<0.7   |   Moderate: corr>0.5 & rel_rmse<1.0   |   Poor: rest", fontsize=13)

    rows = []
    for d2, _, _ in ce.REFS[comp]:
        v2, _, c2 = counts_for(t, f"{comp}_vs_{d2}")
        rows.append([f"{d2} (n={int(v2.sum())})"] + [f"{c2[c]} ({100 * c2[c] / max(v2.sum(), 1):.1f}%)" for c in TCOL])
    tab = fig.add_axes([0.53, 0.02, 0.43, 0.06 * (len(rows) + 1)])
    tab.axis("off")
    tb = tab.table(cellText=rows, colLabels=["Reference", "Good", "Moderate", "Poor"], loc="center", cellLoc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(12); tb.scale(1, 1.8)
    for j, (c, col) in enumerate([("Reference", "#1f5f7f")] + list(TCOL.items())):
        tb[0, j].set_facecolor(col)
        tb[0, j].set_text_props(color="white" if c in ("Reference", "Good", "Poor") else "black", fontweight="bold")
    for i, (d2, _, _) in enumerate(ce.REFS[comp], start=1):
        for j in range(4):
            tb[i, j].set_facecolor("#e8eef3")
            if d2 == ds:
                tb[i, j].set_text_props(fontweight="bold")
    path = OUT / f"{comp}_quality_tiers_vs_{ds}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[map] {k}: {counts} -> {path.name}")


if __name__ == "__main__":
    import sys
    f = OUT / f"{NAME}_NTAL_NTOL_stats.csv"
    t = pd.read_csv(f) if "plot" in sys.argv and f.exists() else run_stats()
    for comp, refs in ce.REFS.items():
        for ds, _, _ in refs:
            tier_map(t, comp, ds)

r"""
plot_tier_examples_3x3_final.py -- representative GNSS stations of the good / moderate / poor agreement classes for
HYDL, NTAL and NTOL (Methodology Sect. 3.5.2), FINAL closed-loop PatchFormer, one reference per component:
    HYDL vs MERRA-2 (stats: final_8k2k_HYDL_vs_MERRA2_stats.csv)
    NTAL vs ERA5_IB (stats: final_8k2k_NTAL_NTOL_stats.csv)
    NTOL vs ECCO2   (stats: final_8k2k_NTAL_NTOL_stats.csv)

Classes (component-specific thresholds, as plot_ntal_ntol_quality_tiers_final.py / run_real_gnss_final_merra2.py):
    HYDL, NTAL : good r > 0.7 and rel. RMSE < 0.7; moderate (if not good) r > 0.5 and rel. RMSE < 1.0; poor otherwise
    NTOL       : good r > 0.6 and rel. RMSE < 0.8; moderate (if not good) r > 0.4 and rel. RMSE < 1.0; poor otherwise
Representative station per class, selected independently for each component (identical to pick() in
plot_hydl_tier_examples_final.py): for the poor class only stations with r < 0.5; then stations with at least the
median number of common days of that set; representative = smallest Euclidean distance to the medians of r and
rel. RMSE after dividing each metric by its interquartile range over the same stations.
Statistics are read from the existing stats files (no recomputation). The estimates are re-inferred only for the
selected stations with the final checkpoint (HYDL from hydl_pred_cache.npz); both series are de-meaned over their
common days, as in the statistics. HYDL panels show the full common record; NTAL and NTOL panels show the central
365-day window of the common record for legibility (statistics always refer to the full common record).
Output (G:\Focus_Meeting\PatchFormer_Real_GNSS\final_8k2k): tier_examples_3x3_v2.{png,pdf}, tier_examples_3x3_v2.csv
v2 (4 Nov 2026): same data and selection as plot_tier_examples_3x3_final.py; drawn at 6.5 x 6.6 in (print size) with larger
fonts for print legibility, and all statistics in the panel titles shown with two decimals.
v3 (12 Nov 2026): identical data, selection, statistics and windows as v2. Changes: (1) each panel title also gives the
station's GNSS record (first-last observed year from the dataset mask), so that the 365-day NTAL/NTOL windows are not
mistaken for short records; (2) legend label "Patch-based Transformer estimate"; (3) PNG output only, *_v3.*.
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

import run_real_gnss_separation_2models as rr
from run_real_gnss_final_merra2 import CKPT, NAME, OUT, TCOL

COMP = {  # component: (stats file, key, reference label, output channel, class thresholds r_G, rel_G, r_M, rel_M)
    "HYDL": (f"{NAME}_HYDL_vs_MERRA2_stats.csv", "HYDL_vs_MERRA2", "MERRA-2", 2, (0.7, 0.7, 0.5, 1.0)),
    "NTAL": (f"{NAME}_NTAL_NTOL_stats.csv", "NTAL_vs_ERA5_IB", "ERA5, inverted barometer", 0, (0.7, 0.7, 0.5, 1.0)),
    "NTOL": (f"{NAME}_NTAL_NTOL_stats.csv", "NTOL_vs_ECCO2", "ECCO2", 1, (0.6, 0.8, 0.4, 1.0)),
}
CLASSES = ["Good", "Moderate", "Poor"]


def classes(c, r, thr):
    rg, relg, rm, relm = thr
    good = (c > rg) & (r < relg)
    mod = ~good & (c > rm) & (r < relm)
    return np.where(good, "Good", np.where(mod, "Moderate", "Poor"))


def pick(t, key, thr):
    t = t[t[f"{key}_corr"].notna() & t[f"{key}_rel_rmse"].notna()].copy()
    t["cls"] = classes(t[f"{key}_corr"].values, t[f"{key}_rel_rmse"].values, thr)
    out, counts = {}, t["cls"].value_counts().to_dict()
    for cl in CLASSES:
        g = t[t.cls == cl]
        if cl == "Poor":
            g = g[g[f"{key}_corr"] < 0.5]
        g = g[g[f"{key}_n"] >= g[f"{key}_n"].median()]
        d = 0
        for c in (f"{key}_corr", f"{key}_rel_rmse"):
            iqr = g[c].quantile(0.75) - g[c].quantile(0.25)
            d = d + ((g[c] - g[c].median()) / iqr) ** 2
        out[cl] = g.loc[d.idxmin()]
    return out, counts


def refs_for(comp, D):
    if comp == "HYDL":
        e = rr.load_eost_refs(D)
        return e[:, [r for r, _ in rr.EOST].index("MERRA2")]
    ds = {"NTAL": "ERA5_IB", "NTOL": "ECCO2"}[comp]
    c = np.load(OUT / f"refs_cache_{comp}_{ds}.npz")
    assert np.array_equal(c["stations"], D["stations"])
    return c["ref"]


def fmt(v):
    return f"{float(v):.2f}".replace("-", "\u2212")


def main():
    D = rr.load_data()
    idx = pd.Series(np.arange(len(D["stations"])), index=D["stations"])
    sel, rows = {}, []
    for comp, (f, key, _, _, thr) in COMP.items():
        t = pd.read_csv(OUT / f)
        ex, counts = pick(t, key, thr)
        sel[comp] = ex
        for cl, r in ex.items():
            rows.append(dict(component=comp, cls=cl, station=r.station, lat=r.lat, lon=r.lon, n_common=int(r[f"{key}_n"]),
                             r=r[f"{key}_corr"], rel_rmse=r[f"{key}_rel_rmse"], rmse_mm=r[f"{key}_rms_mm"],
                             class_count=counts.get(cl, 0)))
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "tier_examples_3x3_v3.csv", index=False)
    print(tab.to_string())

    # predictions: HYDL from the cache, NTAL/NTOL re-inferred for the selected stations only
    hcache = np.load(OUT / "hydl_pred_cache.npz")
    assert np.array_equal(hcache["stations"], D["stations"])
    need = sorted({idx[r.station] for comp in ("NTAL", "NTOL") for r in sel[comp].values()})
    Dsub = {k: (v[need] if isinstance(v, np.ndarray) and v.shape[:1] == (len(D["stations"]),) else v) for k, v in D.items()}
    P = rr.separate(dict(kind="grid", ckpt=CKPT, n_src=4), Dsub)
    pos = {s: j for j, s in enumerate(need)}

    plt.rcParams.update({"font.size": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    EST = "#D55E00"
    fig, axes = plt.subplots(3, 3, figsize=(6.5, 6.6))
    lab = iter("abcdefghi")
    for i, (comp, (f, key, refname, ch, _)) in enumerate(COMP.items()):
        ref_all = refs_for(comp, D)
        for j, cl in enumerate(CLASSES):
            ax, r = axes[i, j], sel[comp][cl]
            k = idx[r.station]
            est = hcache["hydl"][k] if comp == "HYDL" else P[pos[k], ch]
            ok = np.isfinite(est) & np.isfinite(ref_all[k])
            e = np.where(ok, est, np.nan); q = np.where(ok, ref_all[k], np.nan)
            e, q = e - np.nanmean(e), q - np.nanmean(q)               # de-meaned over all common days (as the statistics)
            # amplitude ratio and ratio of day-to-day variability (std of differences on consecutive common days)
            tc = np.where(ok)[0]; cons = np.diff(tc) == 1
            amp = np.nanstd(e) / np.nanstd(q)
            dvar = np.std(np.diff(est[tc])[cons]) / np.std(np.diff(ref_all[k][tc])[cons])
            tab.loc[(tab.component == comp) & (tab.cls == cl), ["amp_ratio", "daily_diff_std_ratio"]] = [amp, dvar]
            tt = D["time"]
            first, last = tt[ok][0], tt[ok][-1]                         # full common record in every panel
            w = (tt >= first) & (tt <= last)
            lw_ref, lw_est = (0.6, 0.7) if comp == "HYDL" else (0.3, 0.35)   # thinner lines for daily NTAL/NTOL
            ax.plot(tt[w], q[w], color="k", lw=lw_ref, label="Independent reference", zorder=2)
            ax.plot(tt[w], e[w], color=EST, lw=lw_est, alpha=0.85, label="Patch-based Transformer estimate", zorder=3)
            ax.set_xlim(first, last)
            ax.xaxis.set_major_locator(mdates.YearLocator(4 if (last - first).days < 6000 else 6))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            lat, lon = r.lat, r.lon
            obs = np.where(D["mask"][k])[0]                             # observed GNSS days of this station
            rec = f"GNSS {tt[obs[0]].year}–{tt[obs[-1]].year}"
            tab.loc[(tab.component == comp) & (tab.cls == cl), ["gnss_first", "gnss_last", "gnss_n_valid"]] = \
                [str(tt[obs[0]].date()), str(tt[obs[-1]].date()), len(obs)]
            ax.set_title(f"({next(lab)}) {cl}: {r.station} ({abs(lat):.1f}° {'N' if lat >= 0 else 'S'}, "
                         f"{abs(lon):.1f}° {'E' if lon >= 0 else 'W'})\n"
                         f"r = {fmt(r[f'{key}_corr'])}, rel. RMSE = {fmt(r[f'{key}_rel_rmse'])}\n"
                         f"RMSE = {fmt(r[f'{key}_rms_mm'])} mm; {rec}", loc="left", fontsize=6.6)
            ax.grid(color="0.9", lw=0.5); ax.set_axisbelow(True)
            ax.tick_params(labelsize=6.5)
            if j == 0:
                ax.set_ylabel(f"{comp} (mm)\nvs {refname}", fontsize=7.5)
    tab.to_csv(OUT / "tier_examples_3x3_v3.csv", index=False)
    print(tab[["component", "cls", "station", "amp_ratio", "daily_diff_std_ratio", "gnss_first", "gnss_last",
               "gnss_n_valid"]].round(2).to_string())
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=0.9, w_pad=0.7)
    fig.savefig(OUT / "tier_examples_3x3_v3.png", dpi=400)
    plt.close(fig)
    print("->", OUT / "tier_examples_3x3_v3.png")


if __name__ == "__main__":
    main()

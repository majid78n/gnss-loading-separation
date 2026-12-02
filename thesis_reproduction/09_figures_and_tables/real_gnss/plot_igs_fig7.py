r"""
plot_igs_fig7.py -- Fig. 7 from IGS station series: representative stations of the good / moderate / poor agreement
classes for HYDL (vs MERRA-2), NTAL (vs ERA5 + IB) and NTOL (vs ECCO2).

Selection, classes, statistics and drawing are those of plot_tier_examples_3x3_final_v3.py (classes() and pick() are
imported from it unchanged); only the input changes: igs_stats.csv / pred_igs.npy / refs_*.npz / series_igs_2000_2022.npz
written by run_igs_real_gnss.py. PNG only.
Outputs: igs_tier_examples.csv, fig07_igs_station_examples_v2.png
"""
import os, sys
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

sys.path.insert(0, r"G:\Focus_Meeting")
from plot_tier_examples_3x3_final_v3 import pick, fmt, CLASSES

HERE = Path(r"G:\Focus_Meeting\igs_real_gnss")
COMP = {  # component: (key, reference label, output channel, thresholds, reference cache)
    "HYDL": ("HYDL_vs_MERRA2", "MERRA-2", 2, (0.7, 0.7, 0.5, 1.0), "refs_HYDL_MERRA2.npz"),
    "NTAL": ("NTAL_vs_ERA5_IB", "ERA5, inverted barometer", 0, (0.7, 0.7, 0.5, 1.0), "refs_NTAL_ERA5_IB.npz"),
    "NTOL": ("NTOL_vs_ECCO2", "ECCO2", 1, (0.6, 0.8, 0.4, 1.0), "refs_NTOL_ECCO2.npz"),
}


def main():
    z = np.load(HERE / "series_igs_2000_2022.npz", allow_pickle=True)
    stations, mask, tt = z["stations"], z["mask"], pd.to_datetime(z["dates"])
    P = np.load(HERE / "pred_igs.npy")
    t = pd.read_csv(HERE / "igs_stats.csv")
    assert list(t.station) == list(stations)
    idx = pd.Series(np.arange(len(stations)), index=stations)
    sel, rows = {}, []
    for comp, (key, _, _, thr, _) in COMP.items():
        ex, counts = pick(t, key, thr)
        sel[comp] = ex
        for cl, r in ex.items():
            rows.append(dict(component=comp, cls=cl, station=r.station, lat=r.lat, lon=r.lon, n_common=int(r[f"{key}_n"]),
                             r=r[f"{key}_corr"], rel_rmse=r[f"{key}_rel_rmse"], rmse_mm=r[f"{key}_rms_mm"],
                             class_count=counts.get(cl, 0), n_valid=int(t[f"{key}_corr"].notna().sum())))
    tab = pd.DataFrame(rows)

    plt.rcParams.update({"font.size": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    EST = "#D55E00"
    fig, axes = plt.subplots(3, 3, figsize=(6.5, 6.6))
    lab = iter("abcdefghi")
    for i, (comp, (key, refname, ch, _, rf)) in enumerate(COMP.items()):
        ref_all = np.load(HERE / rf)["ref"]
        for j, cl in enumerate(CLASSES):
            ax, r = axes[i, j], sel[comp][cl]
            k = idx[r.station]
            est = P[k, ch]
            ok = np.isfinite(est) & np.isfinite(ref_all[k])
            e = np.where(ok, est, np.nan); q = np.where(ok, ref_all[k], np.nan)
            e, q = e - np.nanmean(e), q - np.nanmean(q)
            tc = np.where(ok)[0]; cons = np.diff(tc) == 1
            amp = np.nanstd(e) / np.nanstd(q)
            dvar = np.std(np.diff(est[tc])[cons]) / np.std(np.diff(ref_all[k][tc])[cons])
            first, last = tt[ok][0], tt[ok][-1]
            w = (tt >= first) & (tt <= last)
            lw_ref, lw_est = (0.6, 0.7) if comp == "HYDL" else (0.3, 0.35)
            ax.plot(tt[w], q[w], color="k", lw=lw_ref, label="Independent reference", zorder=2)
            ax.plot(tt[w], e[w], color=EST, lw=lw_est, alpha=0.85, label="Patch-based Transformer estimate", zorder=3)
            ax.set_xlim(first, last)
            ax.xaxis.set_major_locator(mdates.YearLocator(4 if (last - first).days < 6000 else 6))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            obs = np.where(mask[k])[0]
            rec = f"GNSS {tt[obs[0]].year}–{tt[obs[-1]].year}"
            m = (tab.component == comp) & (tab.cls == cl)
            tab.loc[m, ["amp_ratio", "daily_diff_std_ratio", "gnss_first", "gnss_last", "gnss_n_valid", "common_first",
                        "common_last"]] = [amp, dvar, str(tt[obs[0]].date()), str(tt[obs[-1]].date()), len(obs),
                                           str(first.date()), str(last.date())]
            lat, lon = r.lat, r.lon
            ax.set_title(f"({next(lab)}) {cl}: {r.station} ({abs(lat):.1f}° {'N' if lat >= 0 else 'S'}, "
                         f"{abs(lon):.1f}° {'E' if lon >= 0 else 'W'})\n"
                         f"r = {fmt(r[f'{key}_corr'])}, rel. RMSE = {fmt(r[f'{key}_rel_rmse'])}\n"
                         f"RMSE = {fmt(r[f'{key}_rms_mm'])} mm; {rec}", loc="left", fontsize=6.6)
            ax.grid(color="0.9", lw=0.5); ax.set_axisbelow(True)
            ax.tick_params(labelsize=6.5)
            if j == 0:
                ax.set_ylabel(f"{comp} (mm)\nvs {refname}", fontsize=7.5)
    tab.to_csv(HERE / "igs_tier_examples.csv", index=False)
    print(tab.round(3).to_string())
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=0.9, w_pad=0.7)
    fig.savefig(HERE / "fig07_igs_station_examples_v2.png", dpi=400)
    plt.close(fig)
    print("->", HERE / "fig07_igs_station_examples_v2.png")


if __name__ == "__main__":
    main()

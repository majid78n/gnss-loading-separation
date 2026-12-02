r"""
compare_ntal_ntol_eost_134.py

For the 134 focus stations, compares the NTAL and NTOL separated by the two PatchFormers
(run_real_gnss_separation_2models.py -> PatchFormer_Real_GNSS\separated\{4src,3src}) with the
EOST loading products:

  NTAL : ATMIB, ERA5_TUGO, ERA5_IB   (G:\ESMGFZ\EOST\NTAL\<DS>\<STA>_*_NEU_daily.*)
         (MERRA2_atm is not on disk -- skipped)
  NTOL : ECCO2, GLORYS               (G:\ESMGFZ\EOST\NTOL\<DS>\<STA>_*_NEU.*)

EOST files: whitespace separated MJD, North, East, Up (mm); the Up column is used, MJD floored
to the calendar day. Several files per station (different DOMES) -> the one with the largest
overlap with the station's GNSS days is used.

Also computed, as a yardstick: agreement between ESMGFZ (the interpolated loadings used as
training-style truth) and each EOST product on the same days -- i.e. how well two independent
loading models agree with each other.

Statistics (same as the maps): common days (>= 30), both de-meaned;
    corr = Pearson r,  RMS [mm],  relative RMSE = RMS / std(reference)

Output: G:\Focus_Meeting\PatchFormer_Real_GNSS\eost_ntal_ntol_134\
  stats_per_station.csv, summary_medians.csv, corr_boxplots.png,
  maps\map_<COMP>_corr_rms_vs_<DS>_4src_vs_3src.png, timeseries\<STA>.png
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import cartopy.crs as ccrs

from run_real_gnss_separation_2models import stats_vs, _map_ax, NPZ, MODEL_COLORS

SEP = Path(r"G:\Focus_Meeting\PatchFormer_Real_GNSS\separated")
OUT = Path(r"G:\Focus_Meeting\PatchFormer_Real_GNSS\eost_ntal_ntol_134")
EOST = Path(r"G:\ESMGFZ\EOST")
MJD_EPOCH = pd.Timestamp("1858-11-17")

REFS = {   # component -> [(name, folder, glob pattern)]
    "NTAL": [("ATMIB", EOST / "NTAL" / "ATMIB", "{s}_*_NEU_daily.atmib"),
             ("ERA5_TUGO", EOST / "NTAL" / "ERA5_TUGO", "{s}_*_NEU_daily.era5"),
             ("ERA5_IB", EOST / "NTAL" / "ERA5_IB", "{s}_*_NEU_daily.era5")],
    "NTOL": [("ECCO2", EOST / "NTOL" / "ECCO2", "{s}_*_NEU.ecco2"),
             ("GLORYS", EOST / "NTOL" / "GLORYS", "{s}_*_NEU.glorys")],
}
MODELS = MODEL_COLORS          # 4src, 3src, residual_real
REF_COLORS = {"ESMGFZ": "k", "ATMIB": "tab:cyan", "ERA5_TUGO": "tab:orange", "ERA5_IB": "tab:purple",
              "ECCO2": "tab:cyan", "GLORYS": "tab:orange"}


def load_eost_up(path):
    a = pd.read_csv(path, sep=r"\s+", header=None, names=["mjd", "N", "E", "U"])
    d = (MJD_EPOCH + pd.to_timedelta(np.floor(a["mjd"].values), unit="D")).normalize()
    s = pd.Series(a["U"].values, index=d)
    return s[~s.index.duplicated(keep="last")]


def best_eost(sta, folder, pattern, want):
    best, best_n, used = None, -1, None
    for f in sorted(folder.glob(pattern.format(s=sta))):
        s = load_eost_up(f)
        n = int(s.index.isin(want).sum())
        if n > best_n:
            best, best_n, used = s, n, f.name
    return best, used


def main():
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "maps").mkdir(exist_ok=True); (OUT / "timeseries").mkdir(exist_ok=True)
    z = np.load(NPZ)
    focus = np.where(z["is_focus"])[0]
    time = pd.to_datetime(z["dates"])
    stations, lat, lon = z["stations"][focus], z["lat"][focus], z["lon"][focus]
    data, mask = z["data"][focus], z["mask"][focus]                      # (134, T, 5), (134, T)
    esm = {"NTAL": np.where(mask, data[..., 1], np.nan), "NTOL": np.where(mask, data[..., 2], np.nan)}
    print(f"[data] {len(stations)} focus stations")

    # model predictions on the common daily grid
    pred = {m: {c: np.full(mask.shape, np.nan) for c in REFS} for m in MODELS}
    for i, sta in enumerate(stations):
        for m in MODELS:
            df = pd.read_csv(SEP / m / f"{sta}.csv", parse_dates=["date"]).set_index("date").reindex(time)
            for c in REFS:
                pred[m][c][i] = df[c].values

    # EOST references on the same grid (all days, not only GNSS days, for plotting)
    refs, log = {c: {} for c in REFS}, []
    for c, lst in REFS.items():
        for name, folder, pattern in lst:
            arr = np.full(mask.shape, np.nan)
            for i, sta in enumerate(stations):
                s, used = best_eost(sta, folder, pattern, time[mask[i]])
                if s is None:
                    log.append(f"{sta} {name}: NO FILE"); continue
                arr[i] = s.reindex(time).values
                log.append(f"{sta} {name}: {used}, {int(np.isfinite(arr[i][mask[i]]).sum())}/{mask[i].sum()} GNSS days covered")
            refs[c][name] = arr
            print(f"[eost] {c} {name}: {int(np.isfinite(arr).any(1).sum())}/{len(stations)} stations have a file")
    (OUT / "eost_matching_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")

    # ---- statistics
    tab = pd.DataFrame({"station": stations, "lat": lat, "lon": lon})
    rows = []
    for c, lst in REFS.items():
        for name, _, _ in lst:
            r = np.where(mask, refs[c][name], np.nan)                   # GNSS days only
            for who, p in [(k, pred[k][c]) for k in MODELS] + [("ESMGFZ", esm[c])]:
                n, corr, rms, rel = stats_vs(p, r)
                key = f"{c}_{who}_vs_{name}"
                tab[f"{key}_n"], tab[f"{key}_corr"], tab[f"{key}_rms_mm"], tab[f"{key}_rel_rmse"] = n, corr, rms, rel
                rows.append(dict(component=c, reference=name, compared=who, n_stations=int(np.isfinite(corr).sum()),
                                 median_corr=np.nanmedian(corr), median_rms_mm=np.nanmedian(rms),
                                 median_rel_rmse=np.nanmedian(rel)))
        for who in MODELS:                                               # model vs ESMGFZ, for reference
            n, corr, rms, rel = stats_vs(pred[who][c], esm[c])
            rows.append(dict(component=c, reference="ESMGFZ", compared=who, n_stations=int(np.isfinite(corr).sum()),
                             median_corr=np.nanmedian(corr), median_rms_mm=np.nanmedian(rms),
                             median_rel_rmse=np.nanmedian(rel)))
    tab.to_csv(OUT / "stats_per_station.csv", index=False)
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "summary_medians.csv", index=False)
    with pd.option_context("display.width", 200):
        print(summ.pivot_table(index=["component", "reference"], columns="compared",
                               values=["median_corr", "median_rel_rmse"], sort=False).round(3))

    # ---- boxplots of per-station correlation
    fig, axes = plt.subplots(1, 2, figsize=(22, 6), gridspec_kw={"width_ratios": [3, 2]})
    for ax, (c, lst) in zip(axes, REFS.items()):
        data_bp, labels, cols = [], [], []
        for name, _, _ in lst:
            for who, col in list(MODELS.items()) + [("ESMGFZ", "0.4")]:
                v = tab[f"{c}_{who}_vs_{name}_corr"].dropna().values
                data_bp.append(v); labels.append(f"{who}\nvs {name}"); cols.append(col)
        bp = ax.boxplot(data_bp, patch_artist=True, showfliers=False)
        for patch, col in zip(bp["boxes"], cols):
            patch.set_facecolor(col); patch.set_alpha(0.5)
        ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=8)
        ax.set_ylim(-0.2, 1); ax.grid(alpha=0.3, axis="y"); ax.set_ylabel("Pearson r (per station)")
        ax.set_title(f"{c}: 134 focus stations\n(grey = ESMGFZ vs product: agreement between loading models)")
    fig.tight_layout(); fig.savefig(OUT / "corr_boxplots.png", dpi=140); plt.close(fig)

    # ---- maps: 2 rows (4src / 3src) x 3 cols (corr, RMS, rel RMSE), shared scales
    for c, lst in REFS.items():
        for name, _, _ in lst:
            keys = {m: f"{c}_{m}_vs_{name}" for m in MODELS}
            vr = np.nanpercentile(np.r_[[tab[f"{k}_rms_mm"] for k in keys.values()]], 95)
            vl = np.nanpercentile(np.r_[[tab[f"{k}_rel_rmse"] for k in keys.values()]], 95)
            fig, axes = plt.subplots(len(keys), 3, figsize=(28, 7 * len(keys)), subplot_kw={"projection": ccrs.Robinson()})
            for r, (m, k) in enumerate(keys.items()):
                for ax, (col, cmap, vmin, vmax, lab) in zip(axes[r], [
                        (f"{k}_corr", "RdYlBu_r", -1, 1, "Pearson correlation"),
                        (f"{k}_rms_mm", "viridis", 0, vr, "RMS (mm)"),
                        (f"{k}_rel_rmse", "magma_r", 0, vl, "Relative RMSE (RMS / std_ref, unitless)")]):
                    _map_ax(ax)
                    v = tab[col].notna()
                    sc = ax.scatter(tab.lon[v], tab.lat[v], c=tab[col][v], cmap=cmap, vmin=vmin, vmax=vmax, s=40,
                                    edgecolors="k", linewidths=0.4, transform=ccrs.PlateCarree())
                    fig.colorbar(sc, ax=ax, orientation="horizontal", pad=0.05, shrink=0.7).set_label(lab)
                    ax.set_title(f"[{m}] Model {c} vs {name}: {lab.split(' (')[0]}  (n={int(v.sum())} stations)")
            fig.suptitle(f"Predicted {c} vs EOST {name} -- 134 focus stations, {' / '.join(keys)} (top to bottom)", fontsize=15)
            fig.tight_layout()
            fig.savefig(OUT / "maps" / f"map_{c}_corr_rms_vs_{name}_all_models.png", dpi=120, bbox_inches="tight")
            plt.close(fig)
            print(f"[map] {c} vs {name}")

    # ---- time series: NTAL and NTOL, full period + last observed year zoom
    dm = lambda a: a - np.nanmean(a)
    for i, sta in enumerate(stations):
        obs = np.where(mask[i])[0]
        z1 = time[obs[-1]]; z0 = z1 - pd.Timedelta(days=365)
        fig, axes = plt.subplots(4, 1, figsize=(16, 15))
        for r, c in enumerate(REFS):
            for ax, zoom in ((axes[2 * r], False), (axes[2 * r + 1], True)):
                gn = np.where(mask[i], 0.0, np.nan)             # show references on GNSS days only
                ax.plot(time, dm(esm[c][i]), color="k", lw=0.8 if zoom else 0.5, label="ESMGFZ")
                for name, _, _ in REFS[c]:
                    ax.plot(time, dm(refs[c][name][i] + gn), color=REF_COLORS[name], lw=0.8 if zoom else 0.5,
                            alpha=0.8, label=name)
                txt = []
                for m, col in MODELS.items():
                    ax.plot(time, dm(pred[m][c][i]), color=col, lw=1.0 if zoom else 0.5, alpha=0.85, label=m)
                    txt.append(f"{m}: " + ", ".join(
                        f"{name} r={tab.loc[i, f'{c}_{m}_vs_{name}_corr']:.2f}" for name, _, _ in REFS[c]))
                ax.set_ylabel(f"{c} [mm]"); ax.grid(alpha=0.3)
                if zoom:
                    ax.set_xlim(z0, z1); ax.set_title(f"{c} -- last observed year", loc="left", fontsize=9)
                    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
                else:
                    ax.set_xlim(time[0], time[-1]); ax.set_title(f"{c} -- " + "   |   ".join(txt), loc="left", fontsize=9)
                    ax.legend(loc="upper right", fontsize=7, ncol=6)
        fig.suptitle(f"{sta}  ({lat[i]:.2f}°, {lon[i]:.2f}°) -- NTAL / NTOL: PatchFormer {' / '.join(MODELS)} vs EOST "
                     f"products and ESMGFZ (de-meaned)", fontweight="bold")
        fig.tight_layout(); fig.savefig(OUT / "timeseries" / f"{sta}.png", dpi=110); plt.close(fig)
    print(f"[timeseries] {len(stations)} figures -> {OUT / 'timeseries'}")
    print("done ->", OUT)


if __name__ == "__main__":
    main()

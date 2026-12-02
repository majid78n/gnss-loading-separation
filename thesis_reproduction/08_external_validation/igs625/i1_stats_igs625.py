r"""
i1_stats_igs625.py -- per-station statistics of the final Patch-based Transformer at the 625 IGS stations of the paper's
GRACE comparison (629 IGS stations with >= 36 months of GRACE overlap), for HYDL, NTAL and NTOL.

Inputs (read only; produced by G:\Focus_Meeting\igs_real_gnss\run_igs_real_gnss.py, the paper's real-data run)
  series_igs_2000_2022.npz  preprocessed IGS combined vertical series + mask (629 stations)
  pred_igs.npy              final-model outputs (629, 4, 8401) mm; channels NTAL, NTOL, HYDL, noise
  refs_HYDL_MERRA2.npz, refs_NTAL_ERA5_IB.npz, refs_NTOL_ECCO2.npz   EOST references (CF)
  G:\Thesis\GRACE_integration\data\station_metrics_igs629.csv        defines the 625 stations
  G:\Focus_Meeting\patchformer_dataset.npz   ESMGFZ training product at the stations (NGL-observed days only)
Statistics as in the paper (common days >= 30, both centred): r, RMSE, relative RMSE, std ratio; tiers as in Sect. 4.5.1;
time-scale split, signal strength (reference / input variance) and coverage as in the NGL report.
Outputs: ..\data\station_stats_igs625.csv, numbers_igs625.json
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)
OUT = Path(r"G:\Thesis\IGS625_RealGNSS_Report\data"); OUT.mkdir(parents=True, exist_ok=True)
I = Path(r"G:\Focus_Meeting\igs_real_gnss")
z = np.load(I / "series_igs_2000_2022.npz")
st_all = [str(s) for s in z["stations"]]
G = pd.read_csv(r"G:\Thesis\GRACE_integration\data\station_metrics_igs629.csv")
s625 = set(G[(G.x == "NN_HYDL") & (G.y == "CSR_land_noice")].station)
idx = np.array([i for i, s in enumerate(st_all) if s in s625]); assert len(idx) == 625
stations = [st_all[i] for i in idx]
mask = z["mask"][idx]; lat = z["lat"][idx].astype(float); lon = z["lon"][idx].astype(float)
dates = pd.to_datetime(z["dates"])
gnss = np.where(mask, z["data"][idx, :, 0], np.nan).astype(float)
P = np.load(I / "pred_igs.npy", mmap_mode="r")
EST = {"NTAL": np.array(P[idx, 0], float), "NTOL": np.array(P[idx, 1], float), "HYDL": np.array(P[idx, 2], float)}
REF = {"HYDL": np.load(I / "refs_HYDL_MERRA2.npz")["ref"][idx].astype(float),
       "NTAL": np.load(I / "refs_NTAL_ERA5_IB.npz")["ref"][idx].astype(float),
       "NTOL": np.load(I / "refs_NTOL_ECCO2.npz")["ref"][idx].astype(float)}
PZ = np.load(r"G:\Focus_Meeting\patchformer_dataset.npz", allow_pickle=True)
pst = list(PZ["stations"]); ch = list(PZ["channels"]); DD = PZ["data"]
ESM = {c: np.stack([DD[pst.index(s), :, ch.index(c.lower())] for s in stations]).astype(float) for c in ("NTAL", "NTOL", "HYDL")}
del DD, PZ
PRI = {"HYDL": "MERRA2", "NTAL": "ERA5_IB", "NTOL": "ECCO2"}
THR = {"HYDL": (0.7, 0.7, 0.5, 1.0), "NTAL": (0.7, 0.7, 0.5, 1.0), "NTOL": (0.6, 0.8, 0.4, 1.0)}


def stats(a, b, min_n=30):
    ok = np.isfinite(a) & np.isfinite(b) & mask
    n = ok.sum(1)
    x = np.where(ok, a, np.nan); y = np.where(ok, b, np.nan)
    x = x - np.nanmean(x, 1, keepdims=True); y = y - np.nanmean(y, 1, keepdims=True)
    sx, sy = np.sqrt(np.nanmean(x ** 2, 1)), np.sqrt(np.nanmean(y ** 2, 1))
    out = dict(n=n, r=np.nanmean(x * y, 1) / (sx * sy), rmse=np.sqrt(np.nanmean((x - y) ** 2, 1)), std_ref=sy, std_ratio=sx / sy)
    out["rel"] = out["rmse"] / sy
    bad = (n < min_n) | ~(sx > 0) | ~(sy > 0)
    for k in ("r", "rmse", "rel", "std_ratio", "std_ref"):
        out[k] = np.where(bad, np.nan, out[k])
    return out


def tiers(r, rel, thr):
    rg, relg, rm, relm = thr
    good = (r > rg) & (rel < relg); mod = ~good & (r > rm) & (rel < relm)
    return np.where(np.isnan(r), "none", np.where(good, "Good", np.where(mod, "Moderate", "Poor")))


def running_mean(a, w=31):
    v = np.isfinite(a)
    cs = np.concatenate([np.zeros((a.shape[0], 1)), np.cumsum(np.where(v, a, 0.0), 1)], 1)
    cn = np.concatenate([np.zeros((a.shape[0], 1)), np.cumsum(v, 1)], 1)
    h = w // 2; T = a.shape[1]
    i0 = np.clip(np.arange(T) - h, 0, T); i1 = np.clip(np.arange(T) + h + 1, 0, T)
    s, n = cs[:, i1] - cs[:, i0], cn[:, i1] - cn[:, i0]
    return np.where((n >= h) & v, s / np.maximum(n, 1), np.nan)


def seasonal_fit(a):
    ty = (dates.year + (dates.dayofyear - 0.5) / 365.25).values; w = 2 * np.pi
    F = np.column_stack([np.ones_like(ty), np.cos(w * ty), np.sin(w * ty), np.cos(2 * w * ty), np.sin(2 * w * ty)])
    out = np.full_like(a, np.nan)
    for i in range(a.shape[0]):
        v = np.isfinite(a[i])
        if v.sum() >= 365:
            c, *_ = np.linalg.lstsq(F[v], a[i, v], rcond=None); out[i, v] = F[v, 1:] @ c[1:]
    return out


T = pd.DataFrame({"station": stations, "lat": lat, "lon": lon, "coverage": mask.mean(1)})
T["island"] = G.drop_duplicates("station").set_index("station").loc[stations, "island"].values
std_in = np.sqrt(np.nanmean((gnss - np.nanmean(gnss, 1, keepdims=True)) ** 2, 1))
for c, p in PRI.items():
    s = stats(EST[c], REF[c])
    for k in ("n", "r", "rmse", "rel", "std_ratio", "std_ref"):
        T[f"{c}_{k}"] = s[k]
    T[f"{c}_tier"] = tiers(s["r"], s["rel"], THR[c])
    T[f"{c}_varratio"] = (s["std_ref"] / std_in) ** 2
    e = stats(ESM[c], REF[c]); T[f"{c}_esmgfz_r"] = e["r"]; T[f"{c}_esmgfz_rel"] = e["rel"]
    e2 = stats(EST[c], ESM[c]); T[f"{c}_vs_esmgfz_r"] = e2["r"]
    a = np.where(np.isfinite(REF[c]) & mask, EST[c], np.nan); b = np.where(np.isfinite(a), REF[c], np.nan)
    if c in ("NTAL", "NTOL"):
        al, bl = running_mean(a), running_mean(b)
        for band, x, y in (("long", al, bl), ("short", a - al, b - bl)):
            q = stats(x, y); T[f"{c}_{band}_r"] = q["r"]; T[f"{c}_{band}_std_ratio"] = q["std_ratio"]
            T[f"{c}_{band}_varshare"] = np.nanvar(y, 1) / np.nanvar(b, 1)
        T[f"{c}_diff_std_ratio"] = np.nanstd(np.diff(a, axis=1), 1) / np.nanstd(np.diff(b, axis=1), 1)
    else:
        as_, bs = seasonal_fit(a), seasonal_fit(b)
        for band, x, y in (("seasonal", as_, bs), ("nonseasonal", a - as_, b - bs)):
            q = stats(x, y); T[f"{c}_{band}_r"] = q["r"]; T[f"{c}_{band}_std_ratio"] = q["std_ratio"]
            T[f"{c}_{band}_varshare"] = np.nanvar(y, 1) / np.nanvar(b - np.nanmean(b, 1, keepdims=True), 1)
T.to_csv(OUT / "station_stats_igs625.csv", index=False)

# verification against the stored IGS statistics
ig = pd.read_csv(I / "igs_stats.csv").set_index("station").loc[stations]
ver = {c: float(np.nanmax(np.abs(T[f"{c}_r"].values - ig[f"{c}_vs_{p}_corr"].values))) for c, p in PRI.items()}
print("max |r - stored igs_stats r|:", ver)
N = dict(n_stations=len(T), verification=ver, coverage_median=float(T.coverage.median()))
for c, p in PRI.items():
    tc = T[f"{c}_tier"].value_counts()
    N[c] = dict(median_r=T[f"{c}_r"].median(), q25_r=T[f"{c}_r"].quantile(.25), q75_r=T[f"{c}_r"].quantile(.75),
                median_rel=T[f"{c}_rel"].median(), median_rmse=T[f"{c}_rmse"].median(), median_std_ratio=T[f"{c}_std_ratio"].median(),
                median_std_ref=T[f"{c}_std_ref"].median(), median_days=float(T[f"{c}_n"].median()),
                tiers={k: int(tc.get(k, 0)) for k in ("Good", "Moderate", "Poor")},
                esmgfz_r=T[f"{c}_esmgfz_r"].median(), esmgfz_rel=T[f"{c}_esmgfz_rel"].median(), vs_esmgfz_r=T[f"{c}_vs_esmgfz_r"].median(),
                spearman_varratio_r=float(T[f"{c}_varratio"].corr(T[f"{c}_r"], method="spearman")),
                spearman_cov_stdratio=float(T.coverage.corr(T[f"{c}_std_ratio"], method="spearman")),
                island_r=T.loc[T.island, f"{c}_r"].median(), nonisland_r=T.loc[~T.island, f"{c}_r"].median(),
                median_varratio=T[f"{c}_varratio"].median())
    if c in ("NTAL", "NTOL"):
        N[c].update(long_r=T[f"{c}_long_r"].median(), short_r=T[f"{c}_short_r"].median(), long_sr=T[f"{c}_long_std_ratio"].median(),
                    short_sr=T[f"{c}_short_std_ratio"].median(), short_share=T[f"{c}_short_varshare"].median(), diff_sr=T[f"{c}_diff_std_ratio"].median())
    else:
        N[c].update(seasonal_r=T["HYDL_seasonal_r"].median(), nonseasonal_r=T["HYDL_nonseasonal_r"].median(),
                    seasonal_sr=T["HYDL_seasonal_std_ratio"].median(), nonseasonal_sr=T["HYDL_nonseasonal_std_ratio"].median(),
                    seasonal_share=T["HYDL_seasonal_varshare"].median())
# NGL (5,044 run) at the same stations
ngl = pd.read_csv(r"G:\Thesis\NGL5044_RealGNSS_Report\data\station_stats_ngl5044.csv").set_index("station")
for c, p in PRI.items():
    a = ngl.reindex(stations)[f"{c}_vs_{p}_r"].values
    ok = np.isfinite(a) & np.isfinite(T[f"{c}_r"].values)
    N[c]["ngl_same_stations_median_r"] = float(np.median(a[ok])); N[c]["n_ngl_common"] = int(ok.sum())
    N[c]["ngl_all_median_r"] = float(ngl[f"{c}_vs_{p}_r"].median())
json.dump(N, open(OUT / "numbers_igs625.json", "w"), indent=1, default=float)
print(json.dumps({c: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in N[c].items()} for c in PRI}, indent=1))

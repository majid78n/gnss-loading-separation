r"""
g2_compare_igs.py -- monthly comparisons at the 629 IGS stations of the paper's real-data evaluation.

Series (daily, mm, on the common 2000-01-01 ... 2022-12-31 axis)
  NN_HYDL  : HYDL estimate of the final Patch-based Transformer from the preprocessed IGS combined time series
             (G:\Focus_Meeting\igs_real_gnss\pred_igs.npy, channel 2; NaN on unobserved days)
  GNSS     : preprocessed IGS vertical time series y_s(t) (network input; trend and steps removed, seasonal kept)
  MERRA2   : EOST MERRA-2 hydrological loading (CF), the paper's HYDL reference (refs_HYDL_MERRA2.npz)
  ESMGFZ   : ESMGFZ HYDL (training product) interpolated to the station (patchformer_dataset.npz, channel 'hydl';
             available on NGL-observed days only)
GRACE (one value per solution, g1_grace_loading_igs.py): CSR_land, CSR_land_noice, CSR_ocean, JPL_land(_noice)

Temporal matching: for every CSR solution whose time_bounds window lies inside 2000-2022, the daily series is
averaged over the days of that window on which the IGS station was observed (and the series is finite); at least 10
days are required (method M2 of the MSc reconstruction).  JPL is matched with its own windows.
Per station and pair (>= 36 common months): both series de-meaned; Pearson r; linear trend removed from both over the
common months -> r_detr, relative RMSE (rms of difference / std of GRACE series), std ratio; joint LSQ fit of
mean + trend + annual + semi-annual -> annual amplitude ratio and phase lag (days, positive = series lags GRACE);
residual after that fit -> non-seasonal r and std ratio; variance reduction VR = 1 - var(xd - yd)/var(xd).
Verification: CSR_land + CSR_ocean vs EOST GRACE loading (CF; G:\ESMGFZ\EOST\GRACE_2), nearest epoch within 10 d,
full GRACE period.  Outputs in ..\data\ (CSV + JSON).
"""
import json
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

D = Path(r"G:\Thesis\GRACE_integration\data")
IGS = Path(r"G:\Focus_Meeting\igs_real_gnss")
MINM = 36

z = np.load(IGS / "series_igs_2000_2022.npz")
stations = [str(s) for s in z["stations"]]
dates = pd.DatetimeIndex(pd.to_datetime(z["dates"]))
mask = z["mask"]
gnss = np.where(mask, z["data"][..., 0], np.nan)
pred = np.load(IGS / "pred_igs.npy", mmap_mode="r")
nn_hydl = np.array(pred[:, 2]); nn_ntal = np.array(pred[:, 0]); nn_ntol = np.array(pred[:, 1])
r_m = np.load(IGS / "refs_HYDL_MERRA2.npz"); assert list(r_m["stations"]) == stations
merra = r_m["ref"].astype(float)
P = np.load(r"G:\Focus_Meeting\patchformer_dataset.npz", allow_pickle=True)
pst = list(P["stations"]); hk = list(P["channels"]).index("hydl")
PD = P["data"]                                     # decompress once (NpzFile re-reads on every access)
esm = np.stack([PD[pst.index(s), :, hk] for s in stations]).astype(float)
del P, PD

G = xr.open_dataset(D / "grace_loading_igs629_nf.nc")   # near-field-integrated series (g1b)
assert list(G.station.values) == stations
t0 = pd.Timestamp("2002-01-01")


def windows(tb):
    return [(t0 + pd.Timedelta(days=float(a)), t0 + pd.Timedelta(days=float(b))) for a, b in tb]


def win_index(win):
    """list of (k, day-index array) for windows fully inside the daily axis."""
    out = []
    for k, (a, b) in enumerate(win):
        a, b = a.normalize(), b.normalize()
        if a < dates[0] or b > dates[-1]:
            continue
        out.append((k, np.nonzero((dates >= a) & (dates <= b))[0]))
    return out


WC = win_index(windows(G.CSR_time_bounds_days.values))
tbj = G.JPL_time_bounds_days.values
WJ = win_index(windows(tbj)) if np.isfinite(tbj).all() else None
tC = pd.DatetimeIndex(G.time.values); tJ = pd.DatetimeIndex(G.time_jpl.values)


def monthly(daily_row, obs_row, W, ntime):
    out = np.full(ntime, np.nan)
    for k, idx in W:
        v = daily_row[idx][obs_row[idx] & np.isfinite(daily_row[idx])]
        if len(v) >= 10:
            out[k] = v.mean()
    return out


def decyear(t):
    t = pd.DatetimeIndex(t)
    return np.asarray(t.year + (t.dayofyear - 0.5) / 365.25, float)


def fitmat(ty):
    w = 2 * np.pi
    return np.column_stack([np.ones_like(ty), ty - ty.mean(), np.cos(w * ty), np.sin(w * ty), np.cos(2 * w * ty), np.sin(2 * w * ty)])


def metrics(x, y, t):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < MINM:
        return None
    x, y, ty = x[ok], y[ok], decyear(t[ok])
    x = x - x.mean(); y = y - y.mean()
    L = np.column_stack([np.ones_like(ty), ty - ty.mean()])
    xd = x - L @ np.linalg.lstsq(L, x, rcond=None)[0]; yd = y - L @ np.linalg.lstsq(L, y, rcond=None)[0]
    F = fitmat(ty)
    cx = np.linalg.lstsq(F, x, rcond=None)[0]; cy = np.linalg.lstsq(F, y, rcond=None)[0]
    ax, ay = np.hypot(cx[2], cx[3]), np.hypot(cy[2], cy[3])
    px, py = np.arctan2(cx[3], cx[2]), np.arctan2(cy[3], cy[2])
    lag = ((px - py + np.pi) % (2 * np.pi) - np.pi) / (2 * np.pi) * 365.25
    xn, yn = x - F @ cx, y - F @ cy
    sx, sy = F[:, 2:] @ cx[2:], F[:, 2:] @ cy[2:]
    return dict(n_months=int(ok.sum()), first=str(t[ok][0].date()), last=str(t[ok][-1].date()),
                r=np.corrcoef(x, y)[0, 1], r_detr=np.corrcoef(xd, yd)[0, 1],
                rel_rmse_detr=np.sqrt(np.mean((xd - yd) ** 2)) / np.std(yd), rmse_detr_mm=np.sqrt(np.mean((xd - yd) ** 2)),
                std_ratio_detr=np.std(xd) / np.std(yd), std_x_detr=np.std(xd), std_y_detr=np.std(yd),
                amp_annual_x=ax, amp_annual_y=ay, amp_ratio_annual=ax / ay, phase_lag_days=lag,
                r_seasonal=np.corrcoef(sx, sy)[0, 1],
                r_nonseasonal=np.corrcoef(xn, yn)[0, 1], std_ratio_nonseasonal=np.std(xn) / np.std(yn),
                std_y_nonseasonal=np.std(yn), var_share_nonseasonal_y=np.var(yn) / np.var(yd),
                VR_detr=1 - np.var(xd - yd) / np.var(xd),
                trend_x=float(np.linalg.lstsq(L, x, rcond=None)[0][1]), trend_y=float(np.linalg.lstsq(L, y, rcond=None)[0][1]))


nC, nJ = len(tC), len(tJ)
g_land = G.CSR_land_nf.values.T; g_noice = G.CSR_land_noice_nf.values.T; g_tot = (G.CSR_land_nf + G.CSR_ocean_nf).values.T
g_pm = G.CSR_land_noice.values.T                       # point-mass only (MSc production discretisation)
j_noice = G.JPL_land_noice.values.T
rows, monthly_store = [], {}
for i, s in enumerate(stations):
    obs = mask[i]
    m = {k: monthly(v[i], obs, WC, nC) for k, v in
         dict(NN_HYDL=nn_hydl, GNSS=gnss, MERRA2=merra, ESMGFZ=esm, NN_NTAL=nn_ntal, NN_NTOL=nn_ntol).items()}
    m["NN_LOADSUM"] = m["NN_HYDL"] + m["NN_NTAL"] + m["NN_NTOL"]
    inwin = np.zeros(nC, bool); inwin[[k for k, _ in WC]] = True
    gl, gn, gt, gp = [np.where(inwin, a[i], np.nan) for a in (g_land, g_noice, g_tot, g_pm)]
    monthly_store[s] = dict(**m, CSR_land=gl, CSR_land_noice=gn, CSR_total=gt)
    pairs = [("NN_HYDL", "CSR_land_noice", m["NN_HYDL"], gn, tC), ("NN_HYDL", "CSR_land", m["NN_HYDL"], gl, tC),
             ("NN_HYDL", "CSR_land_noice_pointmass", m["NN_HYDL"], gp, tC), ("MERRA2", "CSR_land", m["MERRA2"], gl, tC),
             ("MERRA2", "CSR_land_noice", m["MERRA2"], gn, tC), ("ESMGFZ", "CSR_land_noice", m["ESMGFZ"], gn, tC),
             ("GNSS", "CSR_total", m["GNSS"], gt, tC), ("GNSS", "CSR_land_noice", m["GNSS"], gn, tC),
             ("NN_LOADSUM", "CSR_total", m["NN_LOADSUM"], gt, tC),
             ("NN_HYDL", "MERRA2_monthly", m["NN_HYDL"], m["MERRA2"], tC),
             ("ESMGFZ", "MERRA2_monthly", m["ESMGFZ"], m["MERRA2"], tC)]
    if WJ is not None:
        mj = monthly(nn_hydl[i], obs, WJ, nJ)
        inj = np.zeros(nJ, bool); inj[[k for k, _ in WJ]] = True
        jn = np.where(inj, j_noice[i], np.nan)
        pairs.append(("NN_HYDL", "JPL_land_noice", mj, jn, tJ))
        # CSR vs JPL on common epochs (nearest within 10 d)
        a = pd.Series(gn, index=tC).dropna(); b = pd.Series(jn, index=tJ).dropna()
        mm = pd.merge_asof(a.rename("a").reset_index(), b.rename("b").reset_index(), on="index",
                           direction="nearest", tolerance=pd.Timedelta(days=10)).dropna()
        pairs.append(("CSR_land_noice", "JPL_land_noice", mm.a.values, mm.b.values, pd.DatetimeIndex(mm["index"])))
    for xs, ys, x, y, t in pairs:
        r = metrics(np.asarray(x, float), np.asarray(y, float), t)
        if r:
            rows.append(dict(station=s, x=xs, y=ys, **r))
R = pd.DataFrame(rows)
st = pd.DataFrame({"station": stations, "lat": G.lat.values, "lon": G.lon.values, "island": G.island.values})
# ice-affected: |trend(CSR_land) - trend(CSR_land_noice)| > 0.1 mm/yr over 2002-2022 windows
tr = []
for i, s in enumerate(stations):
    a, b = monthly_store[s]["CSR_land"], monthly_store[s]["CSR_land_noice"]
    ok = np.isfinite(a); ty = decyear(tC[ok])
    tr.append(np.polyfit(ty, a[ok], 1)[0] - np.polyfit(ty, b[ok], 1)[0])
st["ice_trend_mm_yr"] = tr
st["ice_affected"] = np.abs(st.ice_trend_mm_yr) > 0.1
R = R.merge(st, on="station")
R.to_csv(D / "station_metrics_igs629.csv", index=False)
np.savez_compressed(D / "monthly_series_igs629.npz", stations=np.array(stations), time=tC.values.astype("datetime64[ns]"),
                    **{k: np.array([monthly_store[s][k] for s in stations]) for k in monthly_store[stations[0]]})


def summ(df):
    cols = ["n_months", "r", "r_detr", "rel_rmse_detr", "rmse_detr_mm", "std_ratio_detr", "amp_ratio_annual",
            "phase_lag_days", "r_seasonal", "r_nonseasonal", "std_ratio_nonseasonal", "var_share_nonseasonal_y", "VR_detr",
            "std_y_detr", "amp_annual_y"]
    S = df.groupby(["x", "y"])[cols].median()
    S["n_stations"] = df.groupby(["x", "y"]).size()
    S["frac_r_detr_gt_0p7"] = df.groupby(["x", "y"]).r_detr.apply(lambda v: float((v > 0.7).mean()))
    S["frac_r_detr_lt_0"] = df.groupby(["x", "y"]).r_detr.apply(lambda v: float((v < 0).mean()))
    S["q25_r_detr"] = df.groupby(["x", "y"]).r_detr.quantile(0.25)
    S["q75_r_detr"] = df.groupby(["x", "y"]).r_detr.quantile(0.75)
    return S


S_all = summ(R); S_all.to_csv(D / "summary_all.csv")
groups = {"continental": R[~R.island & ~R.ice_affected], "island": R[R.island], "ice_affected": R[R.ice_affected & ~R.island]}
pd.concat({g: summ(v) for g, v in groups.items()}).to_csv(D / "summary_groups.csv")
pd.set_option("display.width", 250)
print(S_all[["n_stations", "n_months", "r", "r_detr", "rel_rmse_detr", "std_ratio_detr", "amp_ratio_annual", "phase_lag_days",
             "r_nonseasonal", "VR_detr"]].round(3).to_string())
print(st[["island", "ice_affected"]].sum().to_dict())

# paired test: is NN_HYDL closer to GRACE than the GNSS input itself? (same stations, same months)
a = R[(R.x == "NN_HYDL") & (R.y == "CSR_land_noice")].set_index("station")
b = R[(R.x == "GNSS") & (R.y == "CSR_land_noice")].set_index("station")
c = R[(R.x == "MERRA2") & (R.y == "CSR_land_noice")].set_index("station")
e = R[(R.x == "ESMGFZ") & (R.y == "CSR_land_noice")].set_index("station")
com = a.index.intersection(b.index).intersection(c.index).intersection(e.index)
paired = dict(n_common=len(com),
              frac_NN_gt_GNSS_rdetr=float((a.loc[com].r_detr > b.loc[com].r_detr).mean()),
              median_diff_NN_minus_GNSS_rdetr=float((a.loc[com].r_detr - b.loc[com].r_detr).median()),
              frac_MERRA2_gt_NN_rdetr=float((c.loc[com].r_detr > a.loc[com].r_detr).mean()),
              median_diff_MERRA2_minus_NN_rdetr=float((c.loc[com].r_detr - a.loc[com].r_detr).median()),
              median_diff_ESMGFZ_minus_NN_rdetr=float((e.loc[com].r_detr - a.loc[com].r_detr).median()),
              spearman_NN_vs_MERRA2_rdetr=float(a.loc[com].r_detr.corr(c.loc[com].r_detr, method="spearman")),
              spearman_NN_rdetr_vs_grace_std=float(a.loc[com].r_detr.corr(a.loc[com].std_y_detr, method="spearman")),
              median_r_detr_common=dict(NN=float(a.loc[com].r_detr.median()), GNSS=float(b.loc[com].r_detr.median()),
                                        MERRA2=float(c.loc[com].r_detr.median()), ESMGFZ=float(e.loc[com].r_detr.median())))
# GRACE signal strength terciles for NN
q = a.loc[com].copy(); q["tercile"] = pd.qcut(q.std_y_detr, 3, labels=["low", "mid", "high"])
paired["NN_rdetr_by_grace_std_tercile"] = q.groupby("tercile", observed=True).r_detr.median().round(3).to_dict()
paired["grace_std_tercile_edges_mm"] = [float(v) for v in q.std_y_detr.quantile([1 / 3, 2 / 3]).values]
json.dump(paired, open(D / "paired_tests.json", "w"), indent=1)
print(json.dumps(paired, indent=1))

# ------------------------------------------------------------------ verification vs EOST GRACE (CF)
ver = []
gtot_full = (G.CSR_land_nf + G.CSR_ocean_nf).values
gland_full = G.CSR_land_nf.values
for i, s in enumerate(stations):
    f = glob.glob(fr"G:\ESMGFZ\EOST\GRACE_2\{s}_*_NEU.grace")
    if not f:
        continue
    e = pd.read_csv(f[0], sep=r"\s+", header=None, names=["mjd", "N", "E", "U"])
    e["date"] = pd.Timestamp("1858-11-17") + pd.to_timedelta(e.mjd, "D")
    for tag, arr in (("CSR_total", gtot_full), ("CSR_land", gland_full), ("CSR_total_pointmass", (G.CSR_land + G.CSR_ocean).values)):
        g = pd.DataFrame({"date": tC, "x": arr[:, i]})
        mm = pd.merge_asof(g.sort_values("date"), e.sort_values("date")[["date", "U"]], on="date",
                           direction="nearest", tolerance=pd.Timedelta(days=10)).dropna()
        if len(mm) < MINM:
            continue
        r = metrics(mm.x.values, mm.U.values, pd.DatetimeIndex(mm.date))
        ver.append(dict(station=s, variant=tag, eost_file=os.path.basename(f[0]),
                        eost_first=str(e.date.min().date()), eost_last=str(e.date.max().date()), **r))
V = pd.DataFrame(ver).merge(st, on="station"); V.to_csv(D / "verification_vs_EOST_GRACE_igs629.csv", index=False)
VS = V.groupby(["variant", "island"])[["n_months", "r", "r_detr", "rmse_detr_mm", "std_ratio_detr", "amp_ratio_annual", "phase_lag_days"]].median()
VS["n_stations"] = V.groupby(["variant", "island"]).size()
VS.to_csv(D / "verification_vs_EOST_summary.csv"); print(VS.round(3).to_string())
print("EOST epoch range", V.eost_first.min(), V.eost_last.max())

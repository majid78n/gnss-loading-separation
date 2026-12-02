r"""
n2_analysis.py -- statistics for the NGL 5,044-station real-data report (final Patch-based Transformer).

Inputs (read only)
  G:\Focus_Meeting\patchformer_dataset.npz              NGL input (gnss_up = chain-3 detrend_up_mm) + ESMGFZ ntal/ntol/hydl at
                                                        the stations (bicubic from the native 0.5 deg fields), mask
  ..\data\pred_final_ngl5044.npy                        final-model outputs (n1_inference_final_ngl.py)
  G:\Focus_Meeting\PatchFormer_Real_GNSS\eost_hydl_refs_cache.npz          HYDL refs ERA5, GLDAS2, MERRA2 (EOST, CF)
  G:\Focus_Meeting\PatchFormer_Real_GNSS\final_8k2k\refs_cache_<C>_<DS>.npz NTAL ATMIB/ERA5_TUGO/ERA5_IB, NTOL ECCO2/GLORYS
  G:\Focus_Meeting\PatchFormer_Real_GNSS\final_8k2k\final_8k2k_NTAL_NTOL_stats.csv  original statistics (for verification)
  G:\Focus_Meeting\igs_real_gnss\igs_stats.csv          IGS run of the same model (paired comparison)
Statistics (same definitions as the paper / rr.stats_vs): common days >= 30, both series centred, Pearson r,
RMSE (mm), relative RMSE = RMSE / std(reference), std ratio = std(estimate) / std(reference).
Additional analyses (new): reference ceiling (ESMGFZ and a second independent model vs the primary reference on the
same days), time-scale split (NTAL/NTOL: 31-day running mean vs remainder; HYDL: annual+semi-annual fit vs remainder),
signal-strength dependence (component-to-input variance ratio), geography, NGL vs IGS.
Outputs: ..\data\station_stats_ngl5044.csv, summary_*.csv, numbers.json
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)
OUT = Path(r"G:\Thesis\NGL5044_RealGNSS_Report\data")
FM = Path(r"G:\Focus_Meeting\PatchFormer_Real_GNSS")
z = np.load(r"G:\Focus_Meeting\patchformer_dataset.npz", allow_pickle=True)
ch = list(z["channels"])
stations = [str(s) for s in z["stations"]]
mask = z["mask"]
lat, lon = z["lat"].astype(float), z["lon"].astype(float)
dates = pd.to_datetime(z["dates"])
Dd = z["data"]
gnss = np.where(mask, Dd[..., ch.index("gnss_up")], np.nan)
ESM = {c: np.where(mask, Dd[..., ch.index(c.lower())], np.nan) for c in ("NTAL", "NTOL", "HYDL")}
del Dd
P = np.load(OUT / "pred_final_ngl5044.npy", mmap_mode="r")
EST = {"NTAL": np.array(P[:, 0]), "NTOL": np.array(P[:, 1]), "HYDL": np.array(P[:, 2])}
hy = np.load(FM / "eost_hydl_refs_cache.npz")
assert [str(s) for s in hy["stations"]] == stations
REF = {("HYDL", "ERA5"): hy["refs"][:, 0], ("HYDL", "GLDAS2"): hy["refs"][:, 1], ("HYDL", "MERRA2"): hy["refs"][:, 2]}
for comp, names in (("NTAL", ("ATMIB", "ERA5_TUGO", "ERA5_IB")), ("NTOL", ("ECCO2", "GLORYS"))):
    for ds in names:
        c = np.load(FM / "final_8k2k" / f"refs_cache_{comp}_{ds}.npz")
        assert [str(s) for s in c["stations"]] == stations
        REF[comp, ds] = c["ref"].astype(float)
PRIMARY = {"HYDL": "MERRA2", "NTAL": "ERA5_IB", "NTOL": "ECCO2"}
SECOND = {"HYDL": "GLDAS2", "NTAL": "ERA5_TUGO", "NTOL": "GLORYS"}
THR = {"HYDL": (0.7, 0.7, 0.5, 1.0), "NTAL": (0.7, 0.7, 0.5, 1.0), "NTOL": (0.6, 0.8, 0.4, 1.0)}


def stats(a, b, min_n=30):
    """row-wise stats of a (estimate) vs b (reference) on common finite days; returns dict of arrays."""
    ok = np.isfinite(a) & np.isfinite(b) & mask
    n = ok.sum(1)
    x = np.where(ok, a, np.nan); y = np.where(ok, b, np.nan)
    x = x - np.nanmean(x, 1, keepdims=True); y = y - np.nanmean(y, 1, keepdims=True)
    sx, sy = np.sqrt(np.nanmean(x ** 2, 1)), np.sqrt(np.nanmean(y ** 2, 1))
    r = np.nanmean(x * y, 1) / (sx * sy)
    rmse = np.sqrt(np.nanmean((x - y) ** 2, 1))
    out = dict(n=n, r=r, rmse=rmse, rel=rmse / sy, std_ratio=sx / sy, std_ref=sy)
    bad = (n < min_n) | ~(sx > 0) | ~(sy > 0)
    for k in ("r", "rmse", "rel", "std_ratio", "std_ref"):
        out[k] = np.where(bad, np.nan, out[k])
    return out


def tiers(r, rel, thr):
    rg, relg, rm, relm = thr
    good = (r > rg) & (rel < relg)
    mod = ~good & (r > rm) & (rel < relm)
    return np.where(np.isnan(r), "none", np.where(good, "Good", np.where(mod, "Moderate", "Poor")))


# ---------------------------------------------------------------- per-station table
T = pd.DataFrame({"station": stations, "lat": lat, "lon": lon, "coverage": mask.mean(1)})
meta = pd.read_csv(r"G:\GNSS\NGL_Data\GNSS_Selected_200\station_selection_all_features.csv",
                   usecols=["Station", "Region_Continent"]).drop_duplicates("Station").set_index("Station")
T["continent"] = meta.reindex(T.station).Region_Continent.values
std_in = np.sqrt(np.nanmean((gnss - np.nanmean(gnss, 1, keepdims=True)) ** 2, 1))
T["std_input_mm"] = std_in
for comp in ("HYDL", "NTAL", "NTOL"):
    for ds in [k[1] for k in REF if k[0] == comp]:
        s = stats(EST[comp], REF[comp, ds])
        for k in ("n", "r", "rmse", "rel", "std_ratio", "std_ref"):
            T[f"{comp}_vs_{ds}_{k}"] = s[k]
    p = PRIMARY[comp]
    T[f"{comp}_tier"] = tiers(T[f"{comp}_vs_{p}_r"].values, T[f"{comp}_vs_{p}_rel"].values, THR[comp])
    T[f"{comp}_varratio"] = (T[f"{comp}_vs_{p}_std_ref"] / T.std_input_mm) ** 2       # reference / input variance
    # ceilings on the same days: ESMGFZ (training product) and a second independent model vs the primary reference
    for lab, arr in (("ESMGFZ", ESM[comp]), (SECOND[comp], REF[comp, SECOND[comp]])):
        s = stats(arr, REF[comp, p])
        T[f"ceil_{comp}_{lab}_vs_{p}_r"] = s["r"]; T[f"ceil_{comp}_{lab}_vs_{p}_rel"] = s["rel"]
        T[f"ceil_{comp}_{lab}_vs_{p}_std_ratio"] = s["std_ratio"]
    s = stats(EST[comp], ESM[comp])
    T[f"{comp}_vs_ESMGFZ_r"] = s["r"]; T[f"{comp}_vs_ESMGFZ_rel"] = s["rel"]; T[f"{comp}_vs_ESMGFZ_std_ratio"] = s["std_ratio"]

# verification against the original statistics file
orig = pd.read_csv(FM / "final_8k2k" / "final_8k2k_NTAL_NTOL_stats.csv")
ver = {}
for comp, ds in [("HYDL", "MERRA2"), ("NTAL", "ERA5_IB"), ("NTOL", "ECCO2"), ("NTAL", "ATMIB"), ("NTOL", "GLORYS"), ("HYDL", "ERA5")]:
    d = np.nanmax(np.abs(T[f"{comp}_vs_{ds}_r"].values - orig[f"{comp}_vs_{ds}_corr"].values))
    ver[f"{comp}_vs_{ds}"] = float(d)
print("max |r - original r|:", ver)


# ---------------------------------------------------------------- time-scale split
def running_mean(a, w=31):
    """centred running mean over observed days only (NaN-aware); returns NaN where < w/2 values."""
    out = np.full_like(a, np.nan)
    v = np.isfinite(a)
    cs = np.concatenate([np.zeros((a.shape[0], 1)), np.cumsum(np.where(v, a, 0.0), 1)], 1)
    cn = np.concatenate([np.zeros((a.shape[0], 1)), np.cumsum(v, 1)], 1)
    h = w // 2
    i0 = np.clip(np.arange(a.shape[1]) - h, 0, a.shape[1]); i1 = np.clip(np.arange(a.shape[1]) + h + 1, 0, a.shape[1])
    s = cs[:, i1] - cs[:, i0]; n = cn[:, i1] - cn[:, i0]
    out = np.where((n >= w // 2) & v, s / np.maximum(n, 1), np.nan)
    return out


def seasonal_fit(a):
    """annual + semi-annual least-squares fit per row on finite days (with mean), returns fitted seasonal part."""
    ty = (dates.year + (dates.dayofyear - 0.5) / 365.25).values
    w = 2 * np.pi
    F = np.column_stack([np.ones_like(ty), np.cos(w * ty), np.sin(w * ty), np.cos(2 * w * ty), np.sin(2 * w * ty)])
    out = np.full_like(a, np.nan)
    for i in range(a.shape[0]):
        v = np.isfinite(a[i])
        if v.sum() < 365:
            continue
        c, *_ = np.linalg.lstsq(F[v], a[i, v], rcond=None)
        out[i, v] = F[v, 1:] @ c[1:]
    return out


for comp in ("NTAL", "NTOL"):
    p = PRIMARY[comp]
    e, r_ = EST[comp], np.where(mask, REF[comp, p], np.nan)
    e = np.where(np.isfinite(r_), e, np.nan); r_ = np.where(np.isfinite(e), r_, np.nan)
    el, rl = running_mean(e), running_mean(r_)
    for band, a, b in (("long_gt30d", el, rl), ("short_lt30d", e - el, r_ - rl)):
        s = stats(a, b)
        T[f"{comp}_{band}_r"] = s["r"]; T[f"{comp}_{band}_std_ratio"] = s["std_ratio"]; T[f"{comp}_{band}_rel"] = s["rel"]
        T[f"{comp}_{band}_varshare_ref"] = np.nanvar(b, 1) / np.nanvar(r_, 1)
    # day-to-day smoothness: std of first differences, estimate / reference
    de, dr = np.diff(e, axis=1), np.diff(r_, axis=1)
    T[f"{comp}_diff_std_ratio"] = np.nanstd(de, 1) / np.nanstd(dr, 1)
comp, p = "HYDL", PRIMARY["HYDL"]
e, r_ = EST[comp], np.where(mask, REF[comp, p], np.nan)
e = np.where(np.isfinite(r_), e, np.nan); r_ = np.where(np.isfinite(e), r_, np.nan)
es, rs = seasonal_fit(e), seasonal_fit(r_)
for band, a, b in (("seasonal", es, rs), ("nonseasonal", e - es, r_ - rs)):
    s = stats(a, b)
    T[f"HYDL_{band}_r"] = s["r"]; T[f"HYDL_{band}_std_ratio"] = s["std_ratio"]; T[f"HYDL_{band}_rel"] = s["rel"]
    T[f"HYDL_{band}_varshare_ref"] = np.nanvar(b, 1) / np.nanvar(r_ - np.nanmean(r_, 1, keepdims=True), 1)

T.to_csv(OUT / "station_stats_ngl5044.csv", index=False)

# ---------------------------------------------------------------- summaries
N = {"verification_max_abs_dr": ver, "n_stations": len(T)}
rows = []
for comp in ("HYDL", "NTAL", "NTOL"):
    for ds in [k[1] for k in REF if k[0] == comp]:
        v = T[f"{comp}_vs_{ds}_r"].notna()
        rows.append(dict(component=comp, reference=ds, n_stations=int(v.sum()), median_days=float(T.loc[v, f"{comp}_vs_{ds}_n"].median()),
                         median_r=T.loc[v, f"{comp}_vs_{ds}_r"].median(), q25_r=T.loc[v, f"{comp}_vs_{ds}_r"].quantile(.25),
                         q75_r=T.loc[v, f"{comp}_vs_{ds}_r"].quantile(.75), median_rel=T.loc[v, f"{comp}_vs_{ds}_rel"].median(),
                         median_rmse_mm=T.loc[v, f"{comp}_vs_{ds}_rmse"].median(), median_std_ratio=T.loc[v, f"{comp}_vs_{ds}_std_ratio"].median(),
                         median_std_ref_mm=T.loc[v, f"{comp}_vs_{ds}_std_ref"].median()))
S1 = pd.DataFrame(rows); S1.to_csv(OUT / "summary_medians.csv", index=False); print(S1.round(3).to_string())
N["medians"] = S1.to_dict("records")
tc = {c: T[f"{c}_tier"].value_counts().to_dict() for c in ("HYDL", "NTAL", "NTOL")}
N["tiers"] = tc; print(tc)
ce = []
for comp in ("HYDL", "NTAL", "NTOL"):
    p = PRIMARY[comp]
    ce.append(dict(component=comp, reference=p,
                   estimate_r=T[f"{comp}_vs_{p}_r"].median(), estimate_rel=T[f"{comp}_vs_{p}_rel"].median(),
                   esmgfz_r=T[f"ceil_{comp}_ESMGFZ_vs_{p}_r"].median(), esmgfz_rel=T[f"ceil_{comp}_ESMGFZ_vs_{p}_rel"].median(),
                   second_model=SECOND[comp], second_r=T[f"ceil_{comp}_{SECOND[comp]}_vs_{p}_r"].median(),
                   second_rel=T[f"ceil_{comp}_{SECOND[comp]}_vs_{p}_rel"].median(),
                   estimate_vs_esmgfz_r=T[f"{comp}_vs_ESMGFZ_r"].median(), estimate_vs_esmgfz_std_ratio=T[f"{comp}_vs_ESMGFZ_std_ratio"].median(),
                   frac_estimate_ge_esmgfz=float((T[f"{comp}_vs_{p}_r"] >= T[f"ceil_{comp}_ESMGFZ_vs_{p}_r"]).mean())))
S2 = pd.DataFrame(ce); S2.to_csv(OUT / "summary_ceiling.csv", index=False); print(S2.round(3).to_string())
N["ceiling"] = S2.to_dict("records")
band = {}
for comp, bands in (("NTAL", ("long_gt30d", "short_lt30d")), ("NTOL", ("long_gt30d", "short_lt30d")), ("HYDL", ("seasonal", "nonseasonal"))):
    for b in bands:
        band[f"{comp}_{b}"] = dict(r=T[f"{comp}_{b}_r"].median(), std_ratio=T[f"{comp}_{b}_std_ratio"].median(),
                                   rel=T[f"{comp}_{b}_rel"].median(), varshare_ref=T[f"{comp}_{b}_varshare_ref"].median())
for comp in ("NTAL", "NTOL"):
    band[f"{comp}_diff_std_ratio"] = T[f"{comp}_diff_std_ratio"].median()
N["bands"] = band; print(json.dumps(band, indent=0, default=float))
# signal strength: variance ratio bins (quintiles), Spearman
sig = {}
for comp in ("HYDL", "NTAL", "NTOL"):
    p = PRIMARY[comp]
    q = T[[f"{comp}_varratio", f"{comp}_vs_{p}_r", f"{comp}_vs_{p}_rel", f"{comp}_vs_{p}_std_ratio"]].dropna()
    q["bin"] = pd.qcut(q[f"{comp}_varratio"], 5, labels=False)
    g = q.groupby("bin").median()
    sig[comp] = dict(spearman_r=float(q[f"{comp}_varratio"].corr(q[f"{comp}_vs_{p}_r"], method="spearman")),
                     spearman_rel=float(q[f"{comp}_varratio"].corr(q[f"{comp}_vs_{p}_rel"], method="spearman")),
                     bins=g.reset_index().to_dict("records"), median_varratio=float(q[f"{comp}_varratio"].median()))
N["signal_strength"] = sig
for c in sig:
    print(c, round(sig[c]["spearman_r"], 2), [round(b[f"{c}_vs_{PRIMARY[c]}_r"], 2) for b in sig[c]["bins"]],
          [round(b[f"{c}_varratio"], 3) for b in sig[c]["bins"]])
# geography
geo = {}
T["latband"] = pd.cut(T.lat, [-90, -30, 0, 30, 60, 90], labels=["90-30S", "30S-0", "0-30N", "30-60N", "60-90N"])
for comp in ("HYDL", "NTAL", "NTOL"):
    p = PRIMARY[comp]
    geo[comp] = dict(lat=T.groupby("latband", observed=True)[f"{comp}_vs_{p}_r"].agg(["median", "size"]).round(3).reset_index().astype(str).to_dict("records"),
                     continent=T.groupby("continent")[f"{comp}_vs_{p}_r"].agg(["median", "size"]).round(3).reset_index().astype(str).to_dict("records"))
N["geography"] = geo
print(json.dumps(geo, indent=0)[:3000])
# coverage
cov = {}
for comp in ("HYDL", "NTAL", "NTOL"):
    p = PRIMARY[comp]
    cb = pd.cut(T.coverage, [0, 0.4, 0.7, 1.01], right=False, labels=["<40%", "40-70%", ">=70%"])
    cov[comp] = T.groupby(cb, observed=True)[[f"{comp}_vs_{p}_r", f"{comp}_vs_{p}_rel", f"{comp}_vs_{p}_std_ratio"]].median().round(3).reset_index().astype(str).to_dict("records")
N["coverage"] = cov; N["coverage_median"] = float(T.coverage.median())
# NGL vs IGS (same model, same references)
ig = pd.read_csv(r"G:\Focus_Meeting\igs_real_gnss\igs_stats.csv").set_index("station")
cmp = {}
for comp, key in (("HYDL", "HYDL_vs_MERRA2"), ("NTAL", "NTAL_vs_ERA5_IB"), ("NTOL", "NTOL_vs_ECCO2")):
    a = T.set_index("station")[f"{comp}_vs_{PRIMARY[comp]}_r"]
    b = ig[f"{key}_corr"]
    c = a.index.intersection(b.dropna().index)
    c = [s for s in c if np.isfinite(a[s])]
    d = b[c] - a[c]
    cmp[comp] = dict(n=len(c), median_r_ngl=float(a[c].median()), median_r_igs=float(b[c].median()),
                     median_diff_igs_minus_ngl=float(d.median()), frac_igs_better=float((d > 0).mean()),
                     spearman_ngl_igs=float(a[c].corr(b[c], method="spearman")))
N["ngl_vs_igs"] = cmp; print(json.dumps(cmp, indent=0))
json.dump(N, open(OUT / "numbers.json", "w"), indent=1, default=float)
print("done")

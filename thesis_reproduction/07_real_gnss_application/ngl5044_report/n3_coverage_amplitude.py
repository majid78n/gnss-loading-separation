r"""n3_coverage_amplitude.py -- does the amplitude of the real-data estimates depend on how much of the 8,401-day
input window is observed (the rest is zero-filled, Sect. 3.4 of the paper)?  NGL 5,044 (this report) and, for
comparison, the IGS 629 run of the same model (G:\Focus_Meeting\igs_real_gnss).  Statistic: std ratio
estimate / reference over common days (centred), primary references as in the paper.
Output: ..\data\coverage_amplitude.json, coverage_amplitude_bins.csv"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

D = Path(r"G:\Thesis\NGL5044_RealGNSS_Report\data")
T = pd.read_csv(D / "station_stats_ngl5044.csv")
PRI = {"HYDL": "MERRA2", "NTAL": "ERA5_IB", "NTOL": "ECCO2"}
out, rows = {}, []
edges = [0, 0.2, 0.4, 0.6, 0.8, 1.01]
for c, p in PRI.items():
    sr, r = T[f"{c}_vs_{p}_std_ratio"], T[f"{c}_vs_{p}_r"]
    out[f"NGL_{c}"] = dict(spearman_cov_stdratio=float(T.coverage.corr(sr, method="spearman")),
                           spearman_cov_r=float(T.coverage.corr(r, method="spearman")))
    b = pd.cut(T.coverage, edges, right=False)
    g = T.groupby(b, observed=True).agg(n=("station", "size"), std_ratio=(f"{c}_vs_{p}_std_ratio", "median"), r=(f"{c}_vs_{p}_r", "median"))
    for k, v in g.iterrows():
        rows.append(dict(run="NGL", component=c, coverage_bin=str(k), n=int(v.n), median_std_ratio=v.std_ratio, median_r=v.r))
# IGS run
I = Path(r"G:\Focus_Meeting\igs_real_gnss")
z = np.load(I / "series_igs_2000_2022.npz"); m = z["mask"]; cov = m.mean(1)
P = np.load(I / "pred_igs.npy", mmap_mode="r")
refs = {"HYDL": np.load(I / "refs_HYDL_MERRA2.npz")["ref"], "NTAL": np.load(I / "refs_NTAL_ERA5_IB.npz")["ref"],
        "NTOL": np.load(I / "refs_NTOL_ECCO2.npz")["ref"]}
chn = {"NTAL": 0, "NTOL": 1, "HYDL": 2}
for c in PRI:
    e = np.array(P[:, chn[c]], float); y = refs[c].astype(float)
    ok = np.isfinite(e) & np.isfinite(y) & m
    x_ = np.where(ok, e, np.nan); y_ = np.where(ok, y, np.nan)
    x_ -= np.nanmean(x_, 1, keepdims=True); y_ -= np.nanmean(y_, 1, keepdims=True)
    sr = np.sqrt(np.nanmean(x_ ** 2, 1)) / np.sqrt(np.nanmean(y_ ** 2, 1))
    sr[ok.sum(1) < 30] = np.nan
    s = pd.Series(sr); cv = pd.Series(cov)
    out[f"IGS_{c}"] = dict(spearman_cov_stdratio=float(cv.corr(s, method="spearman")), median_std_ratio=float(np.nanmedian(sr)),
                           median_coverage=float(np.median(cov)))
    b = pd.cut(cv, edges, right=False)
    g = pd.DataFrame({"sr": s, "b": b}).groupby("b", observed=True).sr.agg(["size", "median"])
    for k, v in g.iterrows():
        rows.append(dict(run="IGS", component=c, coverage_bin=str(k), n=int(v["size"]), median_std_ratio=v["median"], median_r=np.nan))
out["NGL_median_coverage"] = float(T.coverage.median())
pd.DataFrame(rows).to_csv(D / "coverage_amplitude_bins.csv", index=False)
json.dump(out, open(D / "coverage_amplitude.json", "w"), indent=1)
print(json.dumps(out, indent=1)); print(pd.DataFrame(rows).round(3).to_string())

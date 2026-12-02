r"""
n4_masking_experiment.py -- controlled test of the coverage/amplitude relation (new analysis for this report).

300 NGL stations observed on >= 80% of the 8,401-day window (random, seed 0) are re-run with the final model after
masking everything before a cut date, so that only the last 100 / 60 / 40 / 20% of the window keeps its observations
(the masked days are treated exactly like real gaps: zero-filled after centring; normalisation over the kept days).
On the days kept in the shortest (20%) case, each run is compared with the primary reference and with the full run.
If amplitude falls with coverage while the station, days, and reference are unchanged, the coverage dependence is
caused by the input handling (zero-filled epochs / normalisation), not by station differences.
Output: ..\data\masking_experiment.csv, masking_experiment_summary.csv
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, r"G:\Focus_Meeting")
import numpy as np
import pandas as pd
import run_real_gnss_separation_2models as rr
from run_real_gnss_final_merra2 import CKPT

OUT = Path(r"G:\Thesis\NGL5044_RealGNSS_Report\data")
FM = Path(r"G:\Focus_Meeting\PatchFormer_Real_GNSS")
D = rr.load_data()
cov = D["mask"].mean(1)
rng = np.random.default_rng(0)
idx = np.sort(rng.choice(np.nonzero(cov >= 0.8)[0], 300, replace=False))
T = D["mask"].shape[1]
refs = {"HYDL": np.load(FM / "eost_hydl_refs_cache.npz")["refs"][idx, 2],
        "NTAL": np.load(FM / "final_8k2k" / "refs_cache_NTAL_ERA5_IB.npz")["ref"][idx],
        "NTOL": np.load(FM / "final_8k2k" / "refs_cache_NTOL_ECCO2.npz")["ref"][idx]}
chn = {"NTAL": 0, "NTOL": 1, "HYDL": 2}
keep_final = np.zeros(T, bool); keep_final[int(T * 0.8):] = True      # evaluation days = last 20% of the window
runs = {}
for f in (1.0, 0.6, 0.4, 0.2):
    Dm = dict(D)
    m = D["mask"][idx].copy()
    m[:, : int(T * (1 - f))] = False
    Dm["mask"] = m
    Dm["data"] = np.where(m[..., None], D["data"][idx], np.nan).astype(np.float32)
    Dm["stations"] = D["stations"][idx]
    runs[f] = rr.separate(dict(kind="grid", ckpt=CKPT, n_src=4), Dm)
    print("run", f, "coverage median", np.median(m.mean(1)), flush=True)
rows = []
for f, P in runs.items():
    for c, k in chn.items():
        e = P[:, k].astype(float); y = refs[c].astype(float); e0 = runs[1.0][:, k].astype(float)
        ok = np.isfinite(e) & np.isfinite(y) & np.isfinite(e0) & keep_final[None, :]
        for i in range(len(idx)):
            v = ok[i]
            if v.sum() < 30:
                continue
            a, b, a0 = e[i, v] - e[i, v].mean(), y[i, v] - y[i, v].mean(), e0[i, v] - e0[i, v].mean()
            rows.append(dict(station=str(D["stations"][idx[i]]), keep_fraction=f, component=c, n=int(v.sum()),
                             r_ref=np.corrcoef(a, b)[0, 1], std_ratio_ref=a.std() / b.std(),
                             r_full=np.corrcoef(a, a0)[0, 1], std_ratio_full=a.std() / a0.std()))
R = pd.DataFrame(rows); R.to_csv(OUT / "masking_experiment.csv", index=False)
S = R.groupby(["component", "keep_fraction"])[["r_ref", "std_ratio_ref", "r_full", "std_ratio_full"]].median()
S["n_stations"] = R.groupby(["component", "keep_fraction"]).size()
S.to_csv(OUT / "masking_experiment_summary.csv"); print(S.round(3).to_string())

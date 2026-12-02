r"""
n1_inference_final_ngl.py -- re-run the FINAL Patch-based Transformer on the 5,044 NGL station time series
(identical to run_real_gnss_final_ntal_ntol.py: same checkpoint, same input G:\Focus_Meeting\patchformer_dataset.npz,
same inference function rr.separate), and store all four outputs so that time-scale and reference-ceiling analyses
can be made. Nothing in G:\Focus_Meeting is written.
Output: ..\data\pred_final_ngl5044.npy  (S, 4, T) float32 mm, NaN on unobserved days; channels NTAL, NTOL, HYDL, noise
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, r"G:\Focus_Meeting")
import numpy as np
import run_real_gnss_separation_2models as rr
from run_real_gnss_final_merra2 import CKPT

OUT = Path(r"G:\Thesis\NGL5044_RealGNSS_Report\data"); OUT.mkdir(parents=True, exist_ok=True)
D = rr.load_data()
print("[model]", CKPT, "device", rr.DEV, flush=True)
P = rr.separate(dict(kind="grid", ckpt=CKPT, n_src=4), D)
np.save(OUT / "pred_final_ngl5044.npy", P.astype(np.float32))
print("saved", P.shape, flush=True)

# consistency check against the stored statistics of the original run
import pandas as pd
eost = rr.load_eost_refs(D)
k = [r for r, _ in rr.EOST].index("MERRA2")
n, corr, rms, rel = rr.stats_vs(P[:, 2], eost[:, k])
t = pd.read_csv(r"G:\Focus_Meeting\PatchFormer_Real_GNSS\final_8k2k\final_8k2k_HYDL_vs_MERRA2_stats.csv")
d = np.nanmax(np.abs(corr - t["HYDL_vs_MERRA2_corr"].values))
print(f"[check] max |r difference| vs stored HYDL_vs_MERRA2 stats: {d:.2e}", flush=True)

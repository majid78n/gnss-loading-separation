r"""i3_coast_and_compare.py -- distance to the coast (from the CSR 0.25 deg land mask) for the NGL 5,044 and IGS 625
stations, and NTAL/NTOL/HYDL agreement in coast-distance classes, for the comparison of the two versions.
Classes: island (no land cell within +-1 deg, IGS only from the GRACE analysis; for NGL recomputed), coastal < 50 km,
50-300 km, > 300 km inland.  Output: ..\data\coast_classes_compare.csv, ..\figures\I8_coast_distance_compare.png"""
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

OUT = Path(r"G:\Thesis\IGS625_RealGNSS_Report")
LM = xr.open_dataset(r"G:\ESMGFZ\GRACE\input\CSR_GRACE_GRACE-FO_RL06_Mascons_v02_LandMask.nc")
lat, lon = LM.lat.values.astype(float), LM.lon.values.astype(float)
ocean = LM.LO_val.values != 1
OLAT, OLON = np.meshgrid(lat, lon, indexing="ij"); olat, olon = OLAT[ocean], OLON[ocean]


def coast_km(slat, slon):
    out = np.empty(len(slat))
    for i, (a, b) in enumerate(zip(slat, slon)):
        sel = np.abs(olat - a) < 6
        la, lo = np.deg2rad(olat[sel]), np.deg2rad(olon[sel])
        a_, b_ = np.deg2rad(a), np.deg2rad(b % 360)
        h = np.sin((la - a_) / 2) ** 2 + np.cos(a_) * np.cos(la) * np.sin((lo - b_) / 2) ** 2
        out[i] = 6371 * 2 * np.arcsin(np.sqrt(h.min())) if sel.any() else 9999
    return out


ngl = pd.read_csv(r"G:\Thesis\NGL5044_RealGNSS_Report\data\station_stats_ngl5044.csv")
igs = pd.read_csv(OUT / "data" / "station_stats_igs625.csv")
ngl["coast_km"] = coast_km(ngl.lat.values, ngl.lon.values)
igs["coast_km"] = coast_km(igs.lat.values, igs.lon.values)
bins, labs = [-1, 50, 300, 1e5], ["< 50 km", "50–300 km", "> 300 km"]
rows = []
for run, T, key in (("NGL 5,044", ngl, lambda c: {"HYDL": "HYDL_vs_MERRA2_r", "NTAL": "NTAL_vs_ERA5_IB_r", "NTOL": "NTOL_vs_ECCO2_r"}[c]),
                    ("IGS 625", igs, lambda c: f"{c}_r")):
    T["cclass"] = pd.cut(T.coast_km, bins, labels=labs)
    for c in ("HYDL", "NTAL", "NTOL"):
        for lab in labs:
            q = T.loc[T.cclass == lab, key(c)]
            rows.append(dict(run=run, component=c, coast_class=lab, n=int(q.notna().sum()), median_r=q.median()))
R = pd.DataFrame(rows); R.to_csv(OUT / "data" / "coast_classes_compare.csv", index=False)
print(R.pivot_table(index=["component", "coast_class"], columns="run", values=["median_r", "n"]).round(2).to_string())
ngl[["station", "coast_km"]].to_csv(OUT / "data" / "coast_km_ngl5044.csv", index=False)
igs[["station", "coast_km"]].to_csv(OUT / "data" / "coast_km_igs625.csv", index=False)

TF = FuncFormatter(lambda v, _: (f"{v:.2f}".rstrip("0").rstrip(".") if abs(v) > 1e-12 else "0"))
plt.rcParams.update({"font.size": 8, "savefig.dpi": 300, "font.family": "DejaVu Sans"})
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
for ax, c in zip(axs, ("HYDL", "NTAL", "NTOL")):
    x = np.arange(3); w = 0.38
    for k, (run, col) in enumerate((("NGL 5,044", "0.55"), ("IGS 625", "#D55E00"))):
        q = R[(R.run == run) & (R.component == c)]
        b = ax.bar(x + (k - 0.5) * w, q.median_r, w, color=col, label=run)
        for xi, v, n in zip(x + (k - 0.5) * w, q.median_r, q.n):
            ax.text(xi, v + 0.015, f"{v:.2f}".rstrip("0").rstrip("."), ha="center", fontsize=6.2)
            ax.text(xi, 0.02, f"n={n}", ha="center", fontsize=5.4, rotation=90, color="white" if k else "black")
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=7); ax.set_title(c, loc="left"); ax.set_ylim(0, 1)
    ax.grid(axis="y", color="0.9", lw=0.5); ax.set_axisbelow(True); ax.yaxis.set_major_formatter(TF)
axs[0].set_ylabel("median correlation r"); axs[0].legend(fontsize=6.5, frameon=False)
fig.supxlabel("distance to the coast", fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "figures" / "I8_coast_distance_compare.png"); plt.close(fig)

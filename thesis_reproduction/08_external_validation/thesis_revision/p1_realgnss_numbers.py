r"""
p1_realgnss_numbers.py -- every number of the expanded real-GNSS section (Sect. 4.5.1-4.5.3, App. D), with its population.
Populations
  IGS-625 : the 625 IGS stations of Table 2 (IGS combined series, >= 36 months of GRACE/GRACE-FO overlap); the same
            stations are used throughout Sect. 4.5 (G:\Thesis\IGS625_RealGNSS_Report\data\station_stats_igs625.csv)
  NGL@625 : NGL input (MSc chain-3 preprocessing) at the same 625 stations
  NGL-5044: NGL input at all 5,044 stations (G:\Thesis\NGL5044_RealGNSS_Report\data\station_stats_ngl5044.csv)
  MASK-300: 300 NGL stations with >= 80% coverage (masking experiment)
Output: ..\data\numbers_realgnss.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(r"G:\Thesis\GRACE_integration\data")
I = pd.read_csv(r"G:\Thesis\IGS625_RealGNSS_Report\data\station_stats_igs625.csv")
NI = json.load(open(r"G:\Thesis\IGS625_RealGNSS_Report\data\numbers_igs625.json"))
G = pd.read_csv(r"G:\Thesis\NGL5044_RealGNSS_Report\data\station_stats_ngl5044.csv")
NG = json.load(open(r"G:\Thesis\NGL5044_RealGNSS_Report\data\numbers.json"))
CA = json.load(open(r"G:\Thesis\NGL5044_RealGNSS_Report\data\coverage_amplitude.json"))
MS = pd.read_csv(r"G:\Thesis\NGL5044_RealGNSS_Report\data\masking_experiment_summary.csv")
CC = pd.read_csv(r"G:\Thesis\IGS625_RealGNSS_Report\data\coast_classes_compare.csv")
REF = pd.read_csv(r"G:\Focus_Meeting\PatchFormer_Real_GNSS\final_8k2k\tableS_reference_agreement.csv")
PRI = {"HYDL": "MERRA2", "NTAL": "ERA5_IB", "NTOL": "ECCO2"}
out = {"populations": {"IGS-625": 625, "NGL-5044": len(G), "MASK-300": 300}}

# IGS-625 overall
for c in PRI:
    t = I[f"{c}_tier"].value_counts()
    v = I[[f"{c}_varratio", f"{c}_r", f"{c}_std_ratio"]].dropna()
    v["q"] = pd.qcut(v[f"{c}_varratio"], 5, labels=False)
    g = v.groupby("q").median()
    out[f"IGS625_{c}"] = dict(n=int(I[f"{c}_r"].notna().sum()), median_r=I[f"{c}_r"].median(), q25_r=I[f"{c}_r"].quantile(.25),
                             q75_r=I[f"{c}_r"].quantile(.75), median_rel=I[f"{c}_rel"].median(), median_std_ratio=I[f"{c}_std_ratio"].median(),
                             median_std_ref_mm=I[f"{c}_std_ref"].median(),
                             frac_good=float(t.get("Good", 0) / 625), frac_moderate=float(t.get("Moderate", 0) / 625), frac_poor=float(t.get("Poor", 0) / 625),
                             frac_rel_lt1=float((I[f"{c}_rel"] < 1).mean()),
                             spearman_varratio_r=float(v[f"{c}_varratio"].corr(v[f"{c}_r"], method="spearman")),
                             quintile_r=[float(x) for x in g[f"{c}_r"]], quintile_std_ratio=[float(x) for x in g[f"{c}_std_ratio"]],
                             quintile_varratio=[float(x) for x in g[f"{c}_varratio"]], median_varratio=float(v[f"{c}_varratio"].median()),
                             spearman_cov_stdratio=float(I.coverage.corr(I[f"{c}_std_ratio"], method="spearman")),
                             spearman_cov_r=float(I.coverage.corr(I[f"{c}_r"], method="spearman")),
                             island_r=float(I.loc[I.island, f"{c}_r"].median()), n_island=int(I.island.sum()))
for k in ("NTAL", "NTOL"):
    out[f"IGS625_{k}"].update({kk: NI[k][kk] for kk in ("long_r", "short_r", "long_sr", "short_sr", "short_share", "diff_sr")})
out["IGS625_HYDL"].update({kk: NI["HYDL"][kk] for kk in ("seasonal_r", "nonseasonal_r", "seasonal_sr", "nonseasonal_sr", "seasonal_share")})
out["IGS625_coverage_median"] = float(I.coverage.median())
out["coast"] = {f"{r.run}|{r.component}|{r.coast_class}": dict(n=int(r.n), median_r=float(r.median_r)) for r in CC.itertuples()}

# NGL vs IGS at the same 625 stations
Gi = G.set_index("station")
paired = {}
for c, p in PRI.items():
    a = Gi.reindex(I.station)[f"{c}_vs_{p}_r"].values; b = I[f"{c}_r"].values
    ok = np.isfinite(a) & np.isfinite(b)
    paired[c] = dict(n=int(ok.sum()), median_ngl=float(np.median(a[ok])), median_igs=float(np.median(b[ok])),
                     spearman=float(pd.Series(a[ok]).corr(pd.Series(b[ok]), method="spearman")),
                     median_diff_igs_minus_ngl=float(np.median(b[ok] - a[ok])), frac_igs_better=float(np.mean(b[ok] > a[ok])))
out["paired_625"] = paired

# NGL-5044 confirmation
ng = {}
for c, p in PRI.items():
    m = [x for x in NG["medians"] if x["component"] == c and x["reference"] == p][0]
    ng[c] = dict(median_r=m["median_r"], median_rel=m["median_rel"], median_std_ratio=m["median_std_ratio"],
                 spearman_varratio_r=NG["signal_strength"][c]["spearman_r"], spearman_cov_stdratio=CA[f"NGL_{c}"]["spearman_cov_stdratio"],
                 spearman_cov_r=CA[f"NGL_{c}"]["spearman_cov_r"], tiers=NG["tiers"][c])
ng["bands"] = NG["bands"]; ng["ceiling"] = NG["ceiling"]
out["NGL5044"] = ng
out["NGL5044_coverage_median"] = NG["coverage_median"]
# masking
out["masking"] = {f"{r.component}|{r.keep_fraction}": dict(r_ref=r.r_ref, std_ratio_ref=r.std_ratio_ref, r_full=r.r_full,
                                                             std_ratio_full=r.std_ratio_full, n=int(r.n_stations)) for r in MS.itertuples()}
# reference-to-reference agreement (NGL station set, NGL observed days)
out["reference_agreement_NGL"] = REF.to_dict("records")
json.dump(out, open(OUT / "numbers_realgnss.json", "w"), indent=1, default=float)
print(json.dumps({k: out[k] for k in ("paired_625",)}, indent=1))
for c in PRI:
    o = out[f"IGS625_{c}"]
    print(c, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items() if not isinstance(v, list)})
    print("  quintiles r", [round(x, 2) for x in o["quintile_r"]], "sr", [round(x, 2) for x in o["quintile_std_ratio"]])

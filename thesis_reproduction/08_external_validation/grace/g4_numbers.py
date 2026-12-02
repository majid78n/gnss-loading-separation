r"""g4_numbers.py -- every number quoted in the GRACE manuscript text, recomputed from the g1/g1b/g2 outputs
-> ..\data\numbers_quoted.json (values rounded only at print time in the text)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

D = Path(r"G:\Thesis\GRACE_integration\data")
R = pd.read_csv(D / "station_metrics_igs629.csv")
V = pd.read_csv(D / "verification_vs_EOST_GRACE_igs629.csv")
P = json.load(open(D / "paired_tests.json"))
G = xr.open_dataset(D / "grace_loading_igs629_nf.nc")
sel = lambda x, y: R[(R.x == x) & (R.y == y)].set_index("station")
N = {}
pairs = {"NN": ("NN_HYDL", "CSR_land_noice"), "NN_withice": ("NN_HYDL", "CSR_land"), "NN_pointmass": ("NN_HYDL", "CSR_land_noice_pointmass"),
         "NN_JPL": ("NN_HYDL", "JPL_land_noice"), "MERRA2": ("MERRA2", "CSR_land_noice"), "ESMGFZ": ("ESMGFZ", "CSR_land_noice"),
         "GNSS_total": ("GNSS", "CSR_total"), "GNSS_land": ("GNSS", "CSR_land_noice"), "NN_vs_MERRA2_monthly": ("NN_HYDL", "MERRA2_monthly"),
         "ESMGFZ_vs_MERRA2_monthly": ("ESMGFZ", "MERRA2_monthly"), "CSR_vs_JPL": ("CSR_land_noice", "JPL_land_noice")}
cols = ["n_months", "r", "r_detr", "rel_rmse_detr", "rmse_detr_mm", "std_ratio_detr", "amp_ratio_annual", "phase_lag_days",
        "r_seasonal", "r_nonseasonal", "std_ratio_nonseasonal", "var_share_nonseasonal_y", "VR_detr", "std_y_detr", "amp_annual_y"]
for k, (x, y) in pairs.items():
    s = sel(x, y)
    N[k] = {"n_stations": int(len(s)), **{c: float(s[c].median()) for c in cols},
            "q25_r_detr": float(s.r_detr.quantile(.25)), "q75_r_detr": float(s.r_detr.quantile(.75)),
            "q25_amp_ratio": float(s.amp_ratio_annual.quantile(.25)), "q75_amp_ratio": float(s.amp_ratio_annual.quantile(.75)),
            "frac_r_detr_gt_0.7": float((s.r_detr > 0.7).mean()), "frac_r_detr_lt_0.5": float((s.r_detr < 0.5).mean()),
            "frac_r_detr_lt_0": float((s.r_detr < 0).mean())}
    for isl in (False, True):
        q = s[s.island == isl]
        N[k]["island" if isl else "nonisland"] = {"n": int(len(q)), "r_detr": float(q.r_detr.median()),
                                                  "amp_ratio_annual": float(q.amp_ratio_annual.median()),
                                                  "std_y_detr": float(q.std_y_detr.median()), "r_nonseasonal": float(q.r_nonseasonal.median())}
nn = sel(*pairs["NN"])
N["NN_lat_bands"] = {str(b): {"n": int(len(g)), "r_detr": float(g.r_detr.median())}
                     for b, g in nn.groupby(pd.cut(nn.lat, [-90, -30, 0, 30, 60, 90]), observed=True)}
N["paired"] = P
gt = sel(*pairs["GNSS_total"]); es = sel(*pairs["ESMGFZ"])
c = nn.index
N["spearman_NN_vs_GNSS_total_r_detr"] = float(nn.r_detr.corr(gt.loc[c].r_detr, method="spearman"))
N["spearman_NN_vs_ESMGFZ_r_detr"] = float(nn.r_detr.corr(es.loc[c].r_detr, method="spearman"))
N["NN_annual_amp_over_ESMGFZ_annual_amp_median"] = float((nn.amp_annual_x / es.loc[c].amp_annual_x).median())
N["NN_annual_amp_over_MERRA2_monthly"] = float(sel(*pairs["NN_vs_MERRA2_monthly"]).amp_ratio_annual.median())
N["months_common_quartiles"] = [float(v) for v in nn.n_months.quantile([.25, .5, .75])]
N["stations_total"] = int(G.sizes["station"]); N["stations_islands_all"] = int(G.island.sum())
N["stations_compared"] = int(len(nn))
N["examples"] = {s: {"NN_r_detr": float(nn.loc[s].r_detr), "MERRA2_r_detr": float(sel(*pairs["MERRA2"]).loc[s].r_detr),
                     "NN_amp_ratio": float(nn.loc[s].amp_ratio_annual), "n_months": int(nn.loc[s].n_months)} for s in ("WTZZ", "P012", "ZDC1")}
# verification vs EOST
# estimate vs MERRA-2 as GRACE references; relative RMSE maps (Fig. 8d-e); Fig. 9d station
me = sel(*pairs["MERRA2"]).loc[nn.index]
better_r = nn.r_detr > me.r_detr
better_both = better_r & (nn.rel_rmse_detr < me.rel_rmse_detr)
sta_b = nn[better_both].std_y_detr.idxmax()
N["estimate_vs_MERRA2"] = {"frac_NN_r_gt_MERRA2": float(better_r.mean()), "n_NN_better_both": int(better_both.sum()),
                           "frac_NN_better_both": float(better_both.mean()),
                           "NN_rel_rmse_lt_1": float((nn.rel_rmse_detr < 1).mean()), "MERRA2_rel_rmse_lt_1": float((me.rel_rmse_detr < 1).mean()),
                           "NN_rel_rmse_lt_0.7": float((nn.rel_rmse_detr < 0.7).mean()),
                           "MERRA2_rel_rmse_lt_0.7": float((me.rel_rmse_detr < 0.7).mean()),
                           "MERRA2_r_gt_0.7": float((me.r_detr > 0.7).mean()),
                           "southern_amazon_3_15S_50_70W": {s: {"in_better_both": bool(s in set(nn[better_both].index)),
                                                                 "MERRA2_amp_ratio": float(me.loc[s].amp_ratio_annual)}
                                                             for s in nn[(nn.lat > -15) & (nn.lat < -3) & (nn.lon > -70) & (nn.lon < -50)].index},
                           "island_rel_rmse": {"NN": float(nn[nn.island].rel_rmse_detr.median()), "MERRA2": float(me[nn.island].rel_rmse_detr.median())},
                           "nonisland_rel_rmse": {"NN": float(nn[~nn.island].rel_rmse_detr.median()), "MERRA2": float(me[~nn.island].rel_rmse_detr.median())}}
N["fig9d_station"] = {"station": str(sta_b), "lat": float(nn.loc[sta_b].lat), "lon": float(nn.loc[sta_b].lon),
                      "n_months": int(nn.loc[sta_b].n_months), "grace_annual_amp_mm": float(nn.loc[sta_b].amp_annual_y),
                      "grace_std_mm": float(nn.loc[sta_b].std_y_detr),
                      "NN": {k: float(nn.loc[sta_b][k]) for k in ["r_detr", "rel_rmse_detr", "amp_ratio_annual"]},
                      "MERRA2": {k: float(me.loc[sta_b][k]) for k in ["r_detr", "rel_rmse_detr", "amp_ratio_annual"]},
                      "rule": "largest detrended GRACE std among stations where the estimate beats MERRA-2 in both r and rel. RMSE"}
ver = {}
for (var, isl), g in V.groupby(["variant", "island"]):
    ver[f"{var}_{'island' if isl else 'continental'}"] = {"n": int(len(g)), **{c_: float(g[c_].median()) for c_ in
                                                           ["n_months", "r", "r_detr", "rmse_detr_mm", "std_ratio_detr", "amp_ratio_annual", "phase_lag_days"]},
                                                         "frac_r_detr_gt_0.9": float((g.r_detr > 0.9).mean())}
N["verification_EOST"] = ver
N["EOST_epoch_range"] = [V.eost_first.min(), V.eost_last.max()]
# near-field
d = G.nf_delta_land_noice.values; rms = np.sqrt(np.mean(d ** 2, 0))
N["nearfield_rms_mm"] = {"median": float(np.median(rms)), "p90": float(np.percentile(rms, 90)), "max": float(rms.max()),
                         "max_station": str(G.station.values[rms.argmax()]), "n_gt_1mm": int((rms > 1).sum()),
                         "min_psi_deg": float(np.nanmin(G.min_psi_land_deg.values))}
# GRACE epochs used (inside 2000-2022)
tb = G.CSR_time_bounds_days.values; t0 = pd.Timestamp("2002-01-01")
inside = [(t0 + pd.Timedelta(days=float(b))) <= pd.Timestamp("2022-12-31") for a, b in tb]
N["CSR_solutions_total"] = int(len(tb)); N["CSR_solutions_in_2000_2022"] = int(sum(inside))
N["CSR_first_window_centre"] = str(pd.DatetimeIndex(G.time.values)[0].date()); N["CSR_last_window_centre"] = str(pd.DatetimeIndex(G.time.values)[-1].date())
json.dump(N, open(D / "numbers_quoted.json", "w"), indent=1, default=float)
print(json.dumps({k: N[k] for k in ["NN", "MERRA2", "ESMGFZ", "GNSS_total", "CSR_vs_JPL", "verification_EOST", "nearfield_rms_mm",
                                    "CSR_solutions_in_2000_2022", "NN_lat_bands"]}, indent=0, default=float)[:6000])

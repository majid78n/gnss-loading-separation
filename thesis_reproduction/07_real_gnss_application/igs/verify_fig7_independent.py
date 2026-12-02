r"""
verify_fig7_independent.py -- independent re-computation of everything shown in the IGS Fig. 7.

Independent of run_igs_real_gnss.py / plot_igs_fig7.py except for the preprocessing function (re-used, but its output
is re-read from the raw plh file) and the network class. Re-implemented here: input normalisation and inference, reading
of the reference files from their ORIGINAL sources (not the caches), statistics, class rule, representative-station rule.
"""
import sys, os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"G:\Focus_Meeting"); sys.path.insert(0, r"G:\Focus_Meeting\igs_real_gnss")
from run_real_gnss_separation_2models import PatchFormer, ARCH
import run_igs_real_gnss as R

HERE = Path(r"G:\Focus_Meeting\igs_real_gnss")
CKPT = Path(r"G:\ESMGFZ\Closed-loop Results\patchformer_land_4src_direct_noise_8k2k\best_patchformer_land_4src_direct_noise_8k2k.pt")
EOST = Path(r"G:\ESMGFZ\EOST"); MERRA = Path(r"G:\ESMGFZ\NGL_Cleaned_Data_SignalSeparated")
DATES = pd.date_range("2000-01-01", "2022-12-31", freq="D"); assert len(DATES) == 8401
THR = {"HYDL": (0.7, 0.7, 0.5, 1.0), "NTAL": (0.7, 0.7, 0.5, 1.0), "NTOL": (0.6, 0.8, 0.4, 1.0)}   # user's thresholds
CH = {"NTAL": 0, "NTOL": 1, "HYDL": 2}                                                          # verified empirically

fig = pd.read_csv(HERE / "igs_tier_examples.csv")
model = PatchFormer(4, **ARCH); model.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=False)); model.eval()
steps = R.all_steps()
z = np.load(r"G:\Focus_Meeting\patchformer_dataset.npz", allow_pickle=True); st = [str(s) for s in z["stations"]]


def ref_series(comp, sta, want):
    if comp == "HYDL":
        df = pd.read_csv(MERRA / f"{sta}_source_separation.csv", usecols=["date", "MERRA2_HYDL_up_mm"], parse_dates=["date"])
        return pd.Series(df.MERRA2_HYDL_up_mm.values, index=df.date)
    folder, pat = {"NTAL": (EOST / "NTAL" / "ERA5_IB", f"{sta}_*_NEU_daily.era5"), "NTOL": (EOST / "NTOL" / "ECCO2", f"{sta}_*_NEU.ecco2")}[comp]
    best, bn = None, -1
    for f in sorted(folder.glob(pat)):
        a = pd.read_csv(f, sep=r"\s+", header=None, names=["mjd", "N", "E", "U"])
        s = pd.Series(a.U.values, index=pd.DatetimeIndex(pd.Timestamp("1858-11-17") + pd.to_timedelta(np.floor(a.mjd.values), unit="D")).normalize())
        s = s[~s.index.duplicated(keep="last")]
        n = int(s.index.isin(want).sum())
        if n > bn:
            best, bn = s, n
    return best


rows = []
for _, f in fig.iterrows():
    sta, comp = f.station, f.component
    i = st.index(sta)
    ser, info = R.preprocess(sta, steps.get(sta, []), float(z["lat"][i]), float(z["lon"][i]))
    x = ser.reindex(DATES).values; m = np.isfinite(x)
    mu = x[m].mean(); xc = np.where(m, x - mu, 0.0); sd = np.sqrt((xc[m] ** 2).mean()) + 1e-6
    with torch.no_grad():
        p = model(torch.tensor((xc / sd)[None, None], dtype=torch.float32))[0].numpy() * sd
    est = np.where(m, p[CH[comp]], np.nan)
    ref = ref_series(comp, sta, DATES[m]).reindex(DATES).values
    ok = np.isfinite(est) & np.isfinite(ref)
    e, q = est[ok] - est[ok].mean(), ref[ok] - ref[ok].mean()
    r = np.corrcoef(e, q)[0, 1]; rmse = np.sqrt(np.mean((e - q) ** 2)); rel = rmse / q.std()
    rg, relg, rm, relm = THR[comp]
    cls = "Good" if (r > rg and rel < relg) else ("Moderate" if (r > rm and rel < relm) else "Poor")
    rows.append(dict(comp=comp, panel_cls=f.cls, station=sta, recomputed_cls=cls, n=int(ok.sum()), n_fig=int(f.n_common),
                     r=r, r_fig=f.r, rel=rel, rel_fig=f.rel_rmse, rmse=rmse, rmse_fig=f.rmse_mm,
                     amp=e.std() / q.std(), amp_fig=f.amp_ratio, ref_std_mm=q.std(),
                     gnss=f"{DATES[m][0].year}-{DATES[m][-1].year}", gnss_fig=f"{f.gnss_first[:4]}-{f.gnss_last[:4]}",
                     poor_rule_r_below_0_5=(r < 0.5) if f.cls == "Poor" else None))
out = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(out.round(3).to_string(index=False))
d = lambda a, b: np.nanmax(np.abs(out[a] - out[b]))
print(f"\nmax |diff| vs figure: r {d('r','r_fig'):.2e}, rel {d('rel','rel_fig'):.2e}, rmse {d('rmse','rmse_fig'):.2e} mm, "
      f"amp {d('amp','amp_fig'):.2e}, n {int((out.n - out.n_fig).abs().max())}")
print("class matches panel label:", bool((out.recomputed_cls == out.panel_cls).all()),
      "| GNSS years match:", bool((out.gnss == out.gnss_fig).all()))

# ---- representative-station rule, re-implemented independently on all 629 stations
t = pd.read_csv(HERE / "igs_stats.csv")
for comp, key in (("HYDL", "HYDL_vs_MERRA2"), ("NTAL", "NTAL_vs_ERA5_IB"), ("NTOL", "NTOL_vs_ECCO2")):
    rg, relg, rm, relm = THR[comp]
    v = t.dropna(subset=[f"{key}_corr", f"{key}_rel_rmse"]).copy()
    c, rl = v[f"{key}_corr"], v[f"{key}_rel_rmse"]
    v["cls"] = np.where((c > rg) & (rl < relg), "Good", np.where((c > rm) & (rl < relm), "Moderate", "Poor"))
    picks = {}
    for cl in ("Good", "Moderate", "Poor"):
        g = v[v.cls == cl]
        if cl == "Poor":
            g = g[g[f"{key}_corr"] < 0.5]
        g = g[g[f"{key}_n"] >= g[f"{key}_n"].median()]
        dist = sum(((g[x] - g[x].median()) / (g[x].quantile(.75) - g[x].quantile(.25))) ** 2 for x in (f"{key}_corr", f"{key}_rel_rmse"))
        picks[cl] = g.loc[dist.idxmin(), "station"]
    same = all(picks[cl] == fig[(fig.component == comp) & (fig.cls == cl)].station.iloc[0] for cl in picks)
    print(f"{comp}: classes {v.cls.value_counts().reindex(['Good','Moderate','Poor']).to_dict()} of {len(v)}; "
          f"independent picks {picks}; identical to figure: {same}")

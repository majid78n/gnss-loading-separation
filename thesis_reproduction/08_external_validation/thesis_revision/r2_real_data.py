r"""r2_real_data.py -- real-GNSS recomputations for the thesis revision (final checkpoint outputs, no new inference).

Inputs (read only)
  G:\Thesis\IGS625_RealGNSS_Report\data\station_stats_igs625.csv     per-station statistics of Chapter 4 (IGS-625)
  G:\Focus_Meeting\igs_real_gnss\{series_igs_2000_2022.npz, pred_igs.npy, refs_*.npz}   daily series (629 stations)
  G:\Thesis\NGL5044_RealGNSS_Report\data\station_stats_ngl5044.csv  NGL input at the same stations
  G:\Thesis\GRACE_integration\data\{station_metrics_igs629.csv, monthly_series_igs629.npz}   GRACE comparison
  G:\ESMGFZ\Closed-loop Results\...\tables\per_cell_metrics.csv     training-domain cells and their split
Analyses
  1 Table 4.1 recomputed; bootstrap 95% CIs of the station medians (10,000 resamples of stations, percentile intervals)
  2 Table 4.1 with estimate and reference both detrended over their common days
  3 in-domain vs out-of-domain stations (1-degree cell of the station in the 21,535-cell candidate set or not)
  4 amplitude tracking: log10 std(estimate) vs log10 std(reference) across stations (OLS, bootstrap CI)
  5 paired Wilcoxon signed-rank tests (NGL vs IGS input; estimate vs MERRA-2 / ESMGFZ / GNSS input against GRACE)
  6 GRACE diagnostics: POVE; stations where the estimate beats MERRA-2; ESMGFZ at the same stations; phase lags
Outputs: out/r2_*.csv, out/r2_numbers.json, out/r2_log.txt
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats as ss

OUT = Path(r'G:/Thesis/PoliMi_Thesis/revision/analysis/out'); OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / 'r2_log.txt', 'w')
RNG = np.random.default_rng(20261201)
NB = 10000


def log(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.write(s + '\n'); LOG.flush()


def boot_median(v, nb=NB):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    b = np.median(v[RNG.integers(0, len(v), (nb, len(v)))], axis=1)
    return float(np.median(v)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), len(v)


I = pd.read_csv(r'G:/Thesis/IGS625_RealGNSS_Report/data/station_stats_igs625.csv')
PRI = {'NTAL': 'ERA5_IB', 'HYDL': 'MERRA2', 'NTOL': 'ECCO2'}
THR = {'HYDL': (0.7, 0.7, 0.5, 1.0), 'NTAL': (0.7, 0.7, 0.5, 1.0), 'NTOL': (0.6, 0.8, 0.4, 1.0)}
N = {}

# ---------------------------------------------------------------- 1 Table 4.1 + bootstrap CIs
rows = []
for c in PRI:
    for k, lab in (('r', 'r'), ('rel', 'relative RMSE'), ('std_ratio', 'std ratio')):
        m, lo, hi, n = boot_median(I[f'{c}_{k}'])
        rows.append(dict(component=c, metric=lab, median=m, ci_lo=lo, ci_hi=hi, n=n,
                         q25=I[f'{c}_{k}'].quantile(.25), q75=I[f'{c}_{k}'].quantile(.75)))
    t = I[f'{c}_tier'].value_counts(normalize=True)
    log(f'[1] {c} tiers', {k: round(100 * t.get(k, 0), 1) for k in ('Good', 'Moderate', 'Poor')})
t1 = pd.DataFrame(rows); t1.to_csv(OUT / 'r2_1_table41_bootstrap.csv', index=False); log(t1.round(3).to_string(index=False))

# ---------------------------------------------------------------- 2 detrended Table 4.1
Z = Path(r'G:/Focus_Meeting/igs_real_gnss')
z = np.load(Z / 'series_igs_2000_2022.npz')
st_all = [str(s) for s in z['stations']]
idx = np.array([st_all.index(s) for s in I.station])
mask = z['mask'][idx]
P = np.load(Z / 'pred_igs.npy', mmap_mode='r')
EST = {'NTAL': np.array(P[idx, 0], float), 'NTOL': np.array(P[idx, 1], float), 'HYDL': np.array(P[idx, 2], float)}
REF = {'HYDL': np.load(Z / 'refs_HYDL_MERRA2.npz')['ref'][idx].astype(float),
       'NTAL': np.load(Z / 'refs_NTAL_ERA5_IB.npz')['ref'][idx].astype(float),
       'NTOL': np.load(Z / 'refs_NTOL_ECCO2.npz')['ref'][idx].astype(float)}
tday = np.arange(8401, dtype=float) / 365.25


def station_stats(a, b, detr=False, min_n=30):
    out = {k: np.full(len(a), np.nan) for k in ('r', 'rel', 'std_ratio', 'std_ref', 'n', 'trend_ref', 'trend_est')}
    for i in range(len(a)):
        ok = np.isfinite(a[i]) & np.isfinite(b[i]) & mask[i]
        if ok.sum() < min_n:
            continue
        x, y, t = a[i, ok], b[i, ok], tday[ok]
        x = x - x.mean(); y = y - y.mean()
        F = np.column_stack([np.ones_like(t), t - t.mean()])
        cx = np.linalg.lstsq(F, x, rcond=None)[0]; cy = np.linalg.lstsq(F, y, rcond=None)[0]
        out['trend_est'][i], out['trend_ref'][i] = cx[1], cy[1]
        if detr:
            x = x - F @ cx; y = y - F @ cy
        sx, sy = x.std(), y.std()
        out['r'][i] = (x * y).mean() / (sx * sy); out['rel'][i] = np.sqrt(((x - y) ** 2).mean()) / sy
        out['std_ratio'][i] = sx / sy; out['std_ref'][i] = sy; out['n'][i] = ok.sum()
    return out


def tiers(r, rel, thr):
    rg, relg, rm, relm = thr
    good = (r > rg) & (rel < relg); mod = ~good & (r > rm) & (rel < relm)
    return np.where(np.isnan(r), 'none', np.where(good, 'Good', np.where(mod, 'Moderate', 'Poor')))


rows = []
D = {}
for c in PRI:
    s0 = station_stats(EST[c], REF[c]); s1 = station_stats(EST[c], REF[c], detr=True)
    log(f'[2] {c}: max |r - Table 4.1 source| = {np.nanmax(np.abs(s0["r"] - I[f"{c}_r"].values)):.2e}')
    D[c] = s1
    for lab, s in (('centred (thesis)', s0), ('both detrended', s1)):
        tr = tiers(s['r'], s['rel'], THR[c]); vc = pd.Series(tr).value_counts(normalize=True)
        rows.append(dict(component=c, case=lab, median_r=np.nanmedian(s['r']), q25_r=np.nanpercentile(s['r'], 25),
                         q75_r=np.nanpercentile(s['r'], 75), median_rel=np.nanmedian(s['rel']), median_std_ratio=np.nanmedian(s['std_ratio']),
                         good=100 * vc.get('Good', 0), moderate=100 * vc.get('Moderate', 0), poor=100 * vc.get('Poor', 0),
                         median_abs_trend_ref_mm_per_yr=np.nanmedian(np.abs(s['trend_ref'])),
                         median_abs_trend_est_mm_per_yr=np.nanmedian(np.abs(s['trend_est']))))
t2 = pd.DataFrame(rows); t2.to_csv(OUT / 'r2_2_table41_detrended.csv', index=False); log(t2.round(3).to_string(index=False))
crao = I.index[I.station == 'CRAO']
if len(crao):
    i = crao[0]; log(f'  CRAO NTOL r centred {I.NTOL_r[i]:.2f} -> detrended {D["NTOL"]["r"][i]:.2f}; '
                    f'ref trend {D["NTOL"]["trend_ref"][i]:.3f} mm/yr')

# ---------------------------------------------------------------- 3 training domain
pcm = pd.read_csv(r'G:/ESMGFZ/Closed-loop Results/patchformer_land_4src_direct_noise_8k2k/tables/per_cell_metrics.csv')
cs = dict(zip(zip(pcm.lat.round(1), pcm.lon.round(1)), pcm.split))
keyc = list(zip(np.round(np.floor(I.lat) + 0.5, 1), np.round(np.floor(I.lon) + 0.5, 1)))
I['cell_split'] = [cs.get(k, 'outside') for k in keyc]
I['in_domain'] = I.cell_split != 'outside'
rows = []
for c in PRI:
    for lab, sel in (('in domain', I.in_domain), ('outside domain', ~I.in_domain), ('in a training cell', I.cell_split == 'train'),
                     ('in a validation cell', I.cell_split == 'val'), ('in a test cell', I.cell_split == 'test')):
        m, lo, hi, n = boot_median(I.loc[sel, f'{c}_r'])
        rows.append(dict(component=c, group=lab, n=n, median_r=m, ci_lo=lo, ci_hi=hi,
                         median_rel=np.nanmedian(I.loc[sel, f'{c}_rel']), median_std_ratio=np.nanmedian(I.loc[sel, f'{c}_std_ratio']),
                         median_varratio_pct=100 * np.nanmedian(I.loc[sel, f'{c}_varratio']),
                         share_island=float(I.loc[sel, 'island'].mean())))
    a = I.loc[I.in_domain, f'{c}_r'].dropna(); b = I.loc[~I.in_domain, f'{c}_r'].dropna()
    u = ss.mannwhitneyu(a, b, alternative='two-sided'); N[f'mwu_domain_{c}'] = dict(U=float(u.statistic), p=float(u.pvalue), n_in=len(a), n_out=len(b))
t3 = pd.DataFrame(rows); t3.to_csv(OUT / 'r2_3_domain.csv', index=False); log('[3] domain:'); log(t3.round(3).to_string(index=False))
log('  Mann-Whitney in vs out:', {k: v for k, v in N.items() if k.startswith('mwu')})
# distance of out-of-domain stations to the nearest candidate cell
cl = np.deg2rad(np.c_[pcm.lat.values, pcm.lon.values])
def gc(la, lo):
    la, lo = np.deg2rad(la), np.deg2rad(lo)
    return 6371 * np.arccos(np.clip(np.sin(la) * np.sin(cl[:, 0]) + np.cos(la) * np.cos(cl[:, 0]) * np.cos(lo - cl[:, 1]), -1, 1)).min()
dout = np.array([gc(a, b) for a, b in zip(I.lat[~I.in_domain], I.lon[~I.in_domain])])
N['outside_dist_km'] = dict(median=float(np.median(dout)), p90=float(np.percentile(dout, 90)), max=float(dout.max()))
N['n_in_domain'] = int(I.in_domain.sum()); N['n_outside'] = int((~I.in_domain).sum())
N['outside_island_share'] = float(I.loc[~I.in_domain, 'island'].mean())
log('  outside-domain distance to nearest candidate-cell centre (km):', N['outside_dist_km'], 'islands among outside', N['outside_island_share'])

# ---------------------------------------------------------------- 4 amplitude tracking
rows = []; AT = {}
for c in PRI:
    sref = I[f'{c}_std_ref'].values; sest = I[f'{c}_std_ratio'].values * sref
    ok = np.isfinite(sref) & np.isfinite(sest) & (sref > 0) & (sest > 0)
    X, Yv = np.log10(sref[ok]), np.log10(sest[ok])
    fit = ss.linregress(X, Yv)
    bs = []
    for _ in range(2000):
        k = RNG.integers(0, len(X), len(X)); bs.append(np.polyfit(X[k], Yv[k], 1))
    bs = np.array(bs)
    half = X < np.median(X)
    sl_lo = ss.linregress(X[half], Yv[half]).slope; sl_hi = ss.linregress(X[~half], Yv[~half]).slope
    q = pd.qcut(sref[ok], 5, labels=False)
    qmed = pd.DataFrame({'q': q, 'sref': sref[ok], 'ratio': sest[ok] / sref[ok]}).groupby('q').median()
    rows.append(dict(component=c, n=int(ok.sum()), slope=fit.slope, slope_ci_lo=np.percentile(bs[:, 0], 2.5), slope_ci_hi=np.percentile(bs[:, 0], 97.5),
                     intercept=fit.intercept, intercept_ci_lo=np.percentile(bs[:, 1], 2.5), intercept_ci_hi=np.percentile(bs[:, 1], 97.5),
                     r_log=fit.rvalue, slope_lower_half=sl_lo, slope_upper_half=sl_hi,
                     quintile_sref_mm=list(np.round(qmed.sref.values, 3)), quintile_std_ratio=list(np.round(qmed.ratio.values, 3))))
    AT[c] = dict(sref=sref[ok].tolist(), sest=sest[ok].tolist())
t4 = pd.DataFrame(rows); t4.to_csv(OUT / 'r2_4_amplitude_tracking.csv', index=False); log('[4] amplitude tracking:'); log(t4.round(3).to_string(index=False))
json.dump(AT, open(OUT / 'r2_4_amplitude_points.json', 'w'))

# ---------------------------------------------------------------- 5 paired tests
G5 = pd.read_csv(r'G:/Thesis/NGL5044_RealGNSS_Report/data/station_stats_ngl5044.csv').set_index('station')
GM = pd.read_csv(r'G:/Thesis/GRACE_integration/data/station_metrics_igs629.csv')
def gm(x, y, col='r_detr'):
    return GM[(GM.x == x) & (GM.y == y)].set_index('station')[col]
tests = []
for c, p in PRI.items():
    a = G5.reindex(I.station)[f'{c}_vs_{p}_r'].values; b = I[f'{c}_r'].values
    ok = np.isfinite(a) & np.isfinite(b)
    tests.append(('NGL vs IGS input, r with ' + p + f' ({c})', b[ok] - a[ok], a[ok], b[ok]))
    log(f'[5] {c}: Spearman NGL vs IGS r = {pd.Series(a[ok]).corr(pd.Series(b[ok]), method="spearman"):.4f}; medians {np.median(a[ok]):.3f} / {np.median(b[ok]):.3f}')
est = gm('NN_HYDL', 'CSR_land_noice')
for other, lab in (('MERRA2', 'MERRA-2'), ('ESMGFZ', 'ESMGFZ HYDL')):
    o = gm(other, 'CSR_land_noice'); j = est.index.intersection(o.index)
    tests.append((f'GRACE: estimate vs {lab}, detrended r', est[j].values - o[j].values, o[j].values, est[j].values))
gin = gm('GNSS', 'CSR_total'); j = est.index.intersection(gin.index)
tests.append(('GRACE: estimate (vs GRACE HYDL) vs GNSS input (vs GRACE HYDL + ocean), detrended r', est[j].values - gin[j].values, gin[j].values, est[j].values))
rows = []
for lab, d, a, b in tests:
    w = ss.wilcoxon(d)
    m, lo, hi, n = boot_median(d)
    rows.append(dict(comparison=lab, n_pairs=n, median_first=np.median(a), median_second=np.median(b), median_paired_diff=m,
                     diff_ci_lo=lo, diff_ci_hi=hi, share_second_higher=float(np.mean(d > 0)), W=float(w.statistic), p=float(w.pvalue)))
t5 = pd.DataFrame(rows)
order = np.argsort(t5.p.values); k = len(t5); adj = np.empty(k); run = 0
for rank, i in enumerate(order):
    run = max(run, min(1.0, (k - rank) * t5.p.values[i])); adj[i] = run
t5['p_holm'] = adj
t5.to_csv(OUT / 'r2_5_paired_tests.csv', index=False); log('[5] paired tests:'); log(t5.to_string(index=False))

# GRACE table medians with CIs
rows = []
for x_, y_, lab in (('NN_HYDL', 'CSR_land_noice', 'HYDL estimate'), ('MERRA2', 'CSR_land_noice', 'MERRA-2'),
                    ('ESMGFZ', 'CSR_land_noice', 'ESMGFZ HYDL (training)'), ('GNSS', 'CSR_total', 'GNSS input')):
    for col in ('r_detr', 'rel_rmse_detr', 'amp_ratio_annual', 'phase_lag_days', 'r_nonseasonal'):
        m, lo, hi, n = boot_median(gm(x_, y_, col))
        rows.append(dict(series=lab, metric=col, median=m, ci_lo=lo, ci_hi=hi, n=n))
for x_, y_, lab in (('NN_HYDL', 'JPL_land_noice', 'HYDL estimate vs JPL'), ('CSR_land_noice', 'JPL_land_noice', 'CSR vs JPL')):
    m, lo, hi, n = boot_median(gm(x_, y_, 'phase_lag_days')); rows.append(dict(series=lab, metric='phase_lag_days', median=m, ci_lo=lo, ci_hi=hi, n=n))
t6 = pd.DataFrame(rows); t6.to_csv(OUT / 'r2_6_grace_bootstrap.csv', index=False); log('[6] GRACE medians:'); log(t6.round(3).to_string(index=False))

# ---------------------------------------------------------------- 6 POVE and the "better than MERRA-2" stations
def one(x_, y_, st):
    r = GM[(GM.x == x_) & (GM.y == y_) & (GM.station == st)]
    return r.iloc[0][['r_detr', 'rel_rmse_detr', 'std_ratio_detr', 'amp_ratio_annual']].to_dict() if len(r) else None
N['POVE'] = {lab: one(x_, y_, 'POVE') for x_, y_, lab in (('NN_HYDL', 'CSR_land_noice', 'estimate'), ('MERRA2', 'CSR_land_noice', 'MERRA-2'),
                                                           ('ESMGFZ', 'CSR_land_noice', 'ESMGFZ'), ('GNSS', 'CSR_total', 'GNSS input vs land+ocean'),
                                                           ('GNSS', 'CSR_land_noice', 'GNSS input vs land'))}
log('[6] POVE:', json.dumps(N['POVE'], indent=0))
e_r, e_rel = gm('NN_HYDL', 'CSR_land_noice'), gm('NN_HYDL', 'CSR_land_noice', 'rel_rmse_detr')
m_r, m_rel = gm('MERRA2', 'CSR_land_noice'), gm('MERRA2', 'CSR_land_noice', 'rel_rmse_detr')
z_r, z_rel = gm('ESMGFZ', 'CSR_land_noice'), gm('ESMGFZ', 'CSR_land_noice', 'rel_rmse_detr')
j = e_r.index.intersection(m_r.index).intersection(z_r.index)
better = (e_r[j] > m_r[j]) & (e_rel[j] < m_rel[j])
both_z = better & (z_r[j] > m_r[j]) & (z_rel[j] < m_rel[j])
est_vs_z = better & (e_r[j] > z_r[j]) & (e_rel[j] < z_rel[j])
N['better_than_merra'] = dict(n=int(better.sum()), share=float(better.mean()), n_total=len(j),
                              share_r_only=float((e_r[j] > m_r[j]).mean()),
                              of_which_esmgfz_also_better_than_merra=int(both_z.sum()),
                              of_which_estimate_also_better_than_esmgfz=int(est_vs_z.sum()),
                              esmgfz_better_than_merra_all=float(((z_r[j] > m_r[j]) & (z_rel[j] < m_rel[j])).mean()))
log('  better-than-MERRA-2 stations:', N['better_than_merra'])
# does the estimate carry GRACE information beyond ESMGFZ? residual correlation, monthly, detrended
zz = np.load(r'G:/Thesis/GRACE_integration/data/monthly_series_igs629.npz', allow_pickle=True)
stz = list(zz['stations']); tt_ = pd.DatetimeIndex(zz['time']); ty = (tt_.year + (tt_.dayofyear - 0.5) / 365.25).values
rr = []
for s in I.station:
    i = stz.index(s)
    e, g, m = zz['NN_HYDL'][i], zz['CSR_land_noice'][i], zz['ESMGFZ'][i]
    ok = np.isfinite(e) & np.isfinite(g) & np.isfinite(m)
    if ok.sum() < 36:
        rr.append(np.nan); continue
    F = np.column_stack([np.ones(ok.sum()), ty[ok] - ty[ok].mean()])
    dt = lambda v: v - F @ np.linalg.lstsq(F, v, rcond=None)[0]
    e_, g_, m_ = dt(e[ok]), dt(g[ok]), dt(m[ok])
    rr.append(np.corrcoef(e_ - m_, g_ - m_)[0, 1])
rr = np.array(rr)
N['residual_corr_estimate_minus_esmgfz_vs_grace_minus_esmgfz'] = dict(zip(('median', 'ci_lo', 'ci_hi', 'n'), boot_median(rr)))
N['residual_corr_share_positive'] = float(np.nanmean(rr > 0))
log('  r(estimate - ESMGFZ, GRACE - ESMGFZ):', N['residual_corr_estimate_minus_esmgfz_vs_grace_minus_esmgfz'], 'share > 0', N['residual_corr_share_positive'])
N['median_r_estimate_vs_esmgfz_daily'] = float(I['HYDL_vs_esmgfz_r'].median())
log('  median daily r(estimate, ESMGFZ HYDL at station):', N['median_r_estimate_vs_esmgfz_daily'])
json.dump(N, open(OUT / 'r2_numbers.json', 'w'), indent=1, default=float)
I[['station', 'lat', 'lon', 'cell_split', 'in_domain', 'island']].to_csv(OUT / 'r2_station_domain.csv', index=False)
log('done')

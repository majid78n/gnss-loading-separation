"""Recomputes every number cited in Section 4 (v12) from the final-run outputs and writes a claim register.

No inference. Sources: final-run tables (Colab, tableA-F, per_cell_metrics, cell_split, run_summary), the local
calendar/gap diagnostics (tableG, tableH), and the real-GNSS station-level statistics of the final model.
Output: tables/results_v12_register.csv (claim, value, source)
"""
import json
from pathlib import Path
import numpy as np, pandas as pd

RUN = Path(r'G:/ESMGFZ/Closed-loop Results/patchformer_land_4src_direct_noise_8k2k')
T = RUN / 'tables'
GN = Path(r'G:/Focus_Meeting/PatchFormer_Real_GNSS/final_8k2k')
NPZ = Path(r'G:/Focus_Meeting/patchformer_dataset.npz')
L = ['NTAL', 'NTOL', 'HYDL']
reg = []


def add(claim, value, source):
    reg.append(dict(claim=claim, value=value, source=source))


# ---- run configuration
rs = json.loads((RUN / 'run_summary.json').read_text())
for k in ('n_candidates', 'n_train', 'n_val', 'n_test', 'best_epoch', 'epochs_run', 'n_parameters'):
    add(f'run: {k}', rs[k], 'run_summary.json')
add('run: noise file', rs['noise_file'], 'run_summary.json')

# ---- Table 2 (pooled, normalized, test)
A = pd.read_csv(T / 'tableA_pooled_normalized.csv')
for _, r in A[A.split == 'test'].iterrows():
    c = r.component
    for col in ('ref_std', 'RMSE', 'relRMSE_pct', 'pearson_r', 'amp_ratio', 'bias'):
        if pd.notna(r[col]):
            add(f'Table 2 {c} {col}', r[col], 'tableA_pooled_normalized.csv (test)')
    if c in L:
        add(f'{c} variance share (ref_std^2)', r.ref_std ** 2, 'tableA (test), derived')
        add(f'{c} MSE (RMSE^2)', r.RMSE ** 2, 'tableA (test), derived')
rec = A[(A.split == 'test') & (A.component == 'Reconstruction')].RMSE.iloc[0]
add('reconstruction RMSE squared', rec ** 2, 'tableA (test), derived')
for sp in ('train', 'val'):
    for _, r in A[(A.split == sp) & A.component.isin(L)].iterrows():
        add(f'Table S1 {sp} {r.component} relRMSE / r', f'{r.relRMSE_pct:.2f} / {r.pearson_r:.4f}', 'tableA')
vt = A[A.split.isin(['val', 'test']) & A.component.isin(L)].pivot(index='component', columns='split', values='relRMSE_pct')
add('max |val - test| relRMSE (pp)', float((vt.val - vt.test).abs().max()), 'tableA, derived')

# ---- Table S2 (bands)
E = pd.read_csv(T / 'tableE_error_by_period_band_test.csv', encoding_errors='replace')
for c in L:
    e = E[E.component == c]
    add(f'Table S2 {c} band relRMSE', '/'.join(f'{v:.1f}' for v in e.band_relRMSE_pct), 'tableE')
    add(f'Table S2 {c} error share %', '/'.join(f'{100 * v:.2f}' for v in e.share_of_error_var), 'tableE')
    add(f'Table S2 {c} reference share %', '/'.join(f'{100 * v:.2f}' for v in e.share_of_ref_var), 'tableE')
    add(f'{c} error-share sum %', 100 * e.share_of_error_var.sum(), 'tableE')
    add(f'{c} ref-share sum %', 100 * e.share_of_ref_var.sum(), 'tableE')
    sub = e.band.str.startswith(('7', '<'))
    add(f'{c} < 30 d: ref share % / error share %',
        f'{100 * e[sub].share_of_ref_var.sum():.2f} / {100 * e[sub].share_of_error_var.sum():.2f}', 'tableE, derived')
    add(f'{c} band gain', '/'.join(f'{v:.3f}' for v in e.band_gain), 'tableE')

# ---- per-cell statistics (Colab per_cell_metrics)
P = pd.read_csv(T / 'per_cell_metrics.csv')
smp, tst = P[P.split.isin(['train', 'val'])], P[P.split == 'test']
add('sampled cells n', len(smp), 'per_cell_metrics.csv')
for c in L:
    add(f'sampled median r / relRMSE / RMSE mm {c}',
        f"{smp['r_' + c].median():.4f} / {smp['relrmse_pct_' + c].median():.2f} / {smp['rmse_mm_' + c].median():.3f}",
        'per_cell_metrics (train+val)')
regions = {'south of 60S': smp.lat < -60, '30S-30N': smp.lat.abs() <= 30,
           'Amazon 15S-5N 75-45W': smp.lat.between(-15, 5) & smp.lon.between(-75, -45)}
for k, m in regions.items():
    q = smp[m]
    add(f'sampled {k}: n', len(q), 'per_cell_metrics (train+val)')
    for c in L:
        add(f'sampled {k} {c} median relRMSE % / RMSE mm / r',
            f"{q['relrmse_pct_' + c].median():.2f} / {q['rmse_mm_' + c].median():.3f} / {q['r_' + c].median():.4f}",
            'per_cell_metrics (train+val)')
bands = [(-90, -60), (-60, -30), (-30, 0), (0, 30), (30, 60), (60, 90)]
add('sampled HYDL median r per 30-deg band',
    '/'.join(f"{smp[(smp.lat >= lo) & (smp.lat < hi)].r_HYDL.median():.3f}" for lo, hi in bands), 'per_cell_metrics')
q = smp[smp.lat.between(30, 60) & smp.lon.between(-130, -60)]
add('sampled N America 30-60N NTAL median RMSE mm / relRMSE', f"{q.rmse_mm_NTAL.median():.3f} / {q.relrmse_pct_NTAL.median():.1f}", 'per_cell_metrics')
q = smp[smp.lat.between(50, 75) & smp.lon.between(30, 140)]
add('sampled N Eurasia 50-75N NTAL median RMSE mm / relRMSE', f"{q.rmse_mm_NTAL.median():.3f} / {q.relrmse_pct_NTAL.median():.1f}", 'per_cell_metrics')
add('sampled all NTAL median RMSE mm', smp.rmse_mm_NTAL.median(), 'per_cell_metrics')
# Table S7: regional medians of the sampled cells (boxes in degrees: lat_min, lat_max, lon_min, lon_max)
BOX = {'Antarctica (south of 60° S)': (-90, -60, -180, 180), 'Tropics (30° S–30° N)': (-30, 30, -180, 180),
       'South America': (-56, 12, -82, -34), 'Amazon basin': (-15, 5, -75, -45), 'Congo basin': (-10, 5, 12, 32),
       'Southern Africa': (-35, -15, 10, 40), 'Australia': (-40, -10, 112, 155), 'Central Asia': (35, 50, 55, 100),
       'North America (30–60° N)': (30, 60, -130, -60), 'Northern Eurasia (50–75° N)': (50, 75, 30, 140)}
rows = []
for name, (a, b, c0, c1) in BOX.items():
    q = smp[smp.lat.between(a, b) & smp.lon.between(c0, c1)]
    row = dict(region=name, box=f'{a}..{b} N, {c0}..{c1} E', n=len(q))
    for c in L:
        row[f'{c}_relrmse'] = q['relrmse_pct_' + c].median(); row[f'{c}_rmse_mm'] = q['rmse_mm_' + c].median()
        row[f'{c}_r'] = q['r_' + c].median()
    rows.append(row)
    add(f'Table S7 {name}', ' | '.join(f"{c} {row[c + '_relrmse']:.1f}% {row[c + '_rmse_mm']:.2f} mm r {row[c + '_r']:.3f}" for c in L),
        'per_cell_metrics (train+val)')
pd.DataFrame(rows).to_csv(T / 'tableS7_regional_sampled.csv', index=False)

# ---- test-cell subsets (Table S3)
z = np.load(NPZ)
slat, slon = z['lat'], np.where(z['lon'] > 180, z['lon'] - 360, z['lon'])
add('GNSS stations total', len(slat), 'patchformer_dataset.npz')
add('GNSS stations south of 60S', int((slat < -60).sum()), 'patchformer_dataset.npz')
add('Antarctica (<60S) share of test cells %', 100 * (tst.lat < -60).mean(), 'per_cell_metrics (test)')
st = pd.DataFrame({'lat': np.floor(slat) + 0.5, 'lon': np.floor(slon) + 0.5}).drop_duplicates().assign(f=1)
tst = tst.merge(st, on=['lat', 'lon'], how='left')
na = tst.lon.between(-170, -50) & tst.lat.between(15, 75)
for nm, m in (('all test', tst.lat > -999), ('north of 60S', tst.lat > -60), ('station cells', tst.f == 1),
              ('station cells N America', (tst.f == 1) & na)):
    q = tst[m]
    add(f'Table S3 {nm}: n', len(q), 'per_cell_metrics (test) + station coordinates')
    for c in L:
        add(f'Table S3 {nm} {c} median r / relRMSE / amp',
            f"{q['r_' + c].median():.4f} / {q['relrmse_pct_' + c].median():.2f} / {q['amp_ratio_' + c].median():.4f}",
            'per_cell_metrics (test)')

# ---- calendar diagnostics (Table S4) and gaps (Table S5)
F = pd.read_csv(T / 'tableF_positional_shift_test.csv')
for _, r in F[F.component.isin(L)].iterrows():
    add(f'shift k={r.pe_offset_patches} {r.component} r / relRMSE / amp', f'{r.pearson_r:.4f} / {r.relRMSE_pct:.2f} / {r.amp_ratio:.4f}',
        'tableF_positional_shift_test.csv (Colab)')
G = pd.read_csv(T / 'tableG_calendar_baselines.csv')
for _, r in G.iterrows():
    add(f'Table S4 {r.method} {r.component} r / relRMSE / amp', f'{r.r:.4f} / {r.rel_rmse:.2f} / {r.amp_ratio:.4f}',
        'tableG_calendar_baselines.csv (local rerun)')
nb = pd.read_csv(T / 'tableG_lookup_neighbours.csv')
add('lookup best match: median distance km / median input r / % within 200 km',
    f'{nb.nn_dist_km.median():.0f} / {nb.nn_input_r.median():.3f} / {100 * (nb.nn_dist_km < 200).mean():.1f}', 'tableG_lookup_neighbours.csv')
H = pd.read_csv(T / 'tableH_gap_effect.csv')
for _, r in H.iterrows():
    add(f'Table S5 {r.subset} {r.component} n / r free / r gapped / rel free / rel gapped',
        f'{r.n} / {r.median_r_gapfree:.4f} / {r.median_r_gapped:.4f} / {r.median_relrmse_gapfree:.4f} / {r.median_relrmse_gapped:.4f}',
        'tableH_gap_effect.csv (local rerun)')

# ---- real GNSS (station-level statistics of the final model)
S = pd.read_csv(GN / 'final_8k2k_NTAL_NTOL_stats.csv')
M2 = pd.read_csv(GN / 'final_8k2k_HYDL_vs_MERRA2_stats.csv')
for k in [c[:-5] for c in S.columns if c.endswith('_corr')]:
    v = S[f'{k}_corr'].notna()
    add(f'Table 3 {k}: n / median days / r / RMSE mm / relRMSE',
        f"{int(v.sum())} / {S.loc[v, k + '_n'].median():.0f} / {S.loc[v, k + '_corr'].median():.4f} / "
        f"{S.loc[v, k + '_rms_mm'].median():.4f} / {S.loc[v, k + '_rel_rmse'].median():.4f}", 'final_8k2k_NTAL_NTOL_stats.csv')
d = (S.HYDL_vs_MERRA2_corr - M2.HYDL_vs_MERRA2_corr).abs().max()
add('HYDL vs MERRA2: max |r| difference between the two independent inference runs', d,
    'final_8k2k_NTAL_NTOL_stats.csv vs final_8k2k_HYDL_vs_MERRA2_stats.csv')
Y = pd.read_csv(GN / 'tableS_reference_agreement.csv')
for _, r in Y.iterrows():
    add(f'Table S6 {r.component} {r.model_a}-{r.model_b}: n / days / r / RMSE / rel',
        f'{r.n_stations} / {r.median_common_days} / {r.median_r:.4f} / {r.median_rmse_mm:.4f} / {r.median_rel_rmse:.4f}',
        'tableS_reference_agreement.csv')
add('GNSS median observed coverage', float(np.median(z['mask'].mean(1))), 'patchformer_dataset.npz (mask)')

out = pd.DataFrame(reg)
out.to_csv(T / 'results_v12_register.csv', index=False)
with pd.option_context('display.width', 250, 'display.max_colwidth', 120, 'display.max_rows', 500):
    print(out.to_string(index=False))

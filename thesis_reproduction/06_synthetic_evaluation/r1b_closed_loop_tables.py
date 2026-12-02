r"""r1b_closed_loop_tables.py -- closed-loop numbers for the thesis revision, read ONLY from the existing outputs of
the final Colab run (no inference, no retraining):
  per_cell_metrics.csv          per-cell statistics of all candidate cells (split = train / val / test)
  tableD_error_correlation_test.csv, tableJ_error_correlation_mm.csv   pooled error correlations (normalized / mm)
  tableH_gap_effect.csv         gap experiment (1,000 test cells, station observation masks)
Station locations: NGL-5044 (patchformer_dataset.npz) and IGS-625 (station_stats_igs625.csv); a station belongs to the
1-degree cell whose centre is floor(lat)+0.5, floor(lon)+0.5.
Outputs: out/r1b_*.csv, out/r1b_numbers.json
"""
import json
from pathlib import Path
import numpy as np, pandas as pd

T = Path(r'G:/ESMGFZ/Closed-loop Results/patchformer_land_4src_direct_noise_8k2k/tables')
OUT = Path(r'G:/Thesis/PoliMi_Thesis/revision/analysis/out')
C = ['NTAL', 'NTOL', 'HYDL']
pc = pd.read_csv(T / 'per_cell_metrics.csv')
te = pc[pc.split == 'test'].copy()
te['key'] = list(zip(te.lat.round(1), te.lon.round(1)))


def key(lat, lon):
    return set(zip(np.round(np.floor(lat) + 0.5, 1), np.round(np.floor(lon) + 0.5, 1)))


z = np.load(r'G:/Focus_Meeting/patchformer_dataset.npz', allow_pickle=True)
ngl = key(z['lat'].astype(float), z['lon'].astype(float))
igs = pd.read_csv(r'G:/Thesis/IGS625_RealGNSS_Report/data/station_stats_igs625.csv')
igsk = key(igs.lat.values, igs.lon.values)
SUB = {'All test cells': np.ones(len(te), bool), 'North of 60° S': (te.lat > -60).values, 'South of 60° S': (te.lat < -60).values,
       'Containing an NGL station': te.key.isin(ngl).values, 'Containing an IGS station': te.key.isin(igsk).values}
rows = []
for lab, s in SUB.items():
    d = te[s]
    for c in C:
        rows.append(dict(subset=lab, n_cells=len(d), component=c, median_r=d[f'r_{c}'].median(),
                         median_rel_rmse_pct=d[f'relrmse_pct_{c}'].median(), median_amp_ratio=d[f'amp_ratio_{c}'].median(),
                         median_var_share_pct=100 * d[f'var_share_{c}'].median(), share_r_below_08=float((d[f'r_{c}'] < 0.8).mean()),
                         median_ref_std_mm=d[f'ref_std_mm_{c}'].median()))
sub = pd.DataFrame(rows); sub.to_csv(OUT / 'r1b_station_cell_subsets.csv', index=False)
print(sub.round(3).to_string(index=False))
N = dict(n_test=len(te), share_south60=float(SUB['South of 60° S'].mean()),
         n_ngl_cells=int(SUB['Containing an NGL station'].sum()), n_igs_cells=int(SUB['Containing an IGS station'].sum()),
         ngl_cells_south60=int((SUB['Containing an NGL station'] & SUB['South of 60° S']).sum()))
# where do the station cells lie relative to the variance-share distribution?
for c in C:
    N[f'spearman_varshare_relrmse_{c}'] = float(te[f'var_share_{c}'].corr(te[f'relrmse_pct_{c}'], method='spearman'))
# error correlations (existing tables)
eD = pd.read_csv(T / 'tableD_error_correlation_test.csv', index_col=0)
eJ = pd.read_csv(T / 'tableJ_error_correlation_mm.csv', index_col=0)
rows = []
for a in eJ.index:
    for b in eJ.columns:
        if list(eJ.index).index(a) < list(eJ.columns).index(b):
            rows.append(dict(pair=f'{a} - {b}', r_mm=eJ.loc[a, b], r_normalized=eD.loc[a, b]))
ec = pd.DataFrame(rows); ec.to_csv(OUT / 'r1b_error_correlations.csv', index=False); print(ec.round(3).to_string(index=False))
N['run_summary_noise_vs_summed_loading_error_corr'] = json.load(open(T.parent / 'run_summary.json'))['noise_vs_summed_loading_error_corr']
gh = pd.read_csv(T / 'tableH_gap_effect.csv'); gh.to_csv(OUT / 'r1b_gap_effect.csv', index=False)
print(gh.round(3).to_string(index=False))
json.dump(N, open(OUT / 'r1b_numbers.json', 'w'), indent=1)
print(N)

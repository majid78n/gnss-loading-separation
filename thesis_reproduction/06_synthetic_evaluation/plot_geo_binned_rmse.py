"""Per-cell RMSE (mm) and relative RMSE (%) of the NTAL, NTOL and HYDL test estimates, summarized in fixed-width
longitude (10 deg) and latitude (5 deg) bins. Two figures, each with a longitude and a latitude panel:
    fig_geo_relrmse_lon_lat   median and 25-75th percentile of per-cell relative RMSE (%)
    fig_geo_rmse_lon_lat      median and 25-75th percentile of per-cell RMSE (mm)

Per-cell metrics come from tables/per_cell_metrics.csv (final run, test split, 11,535 cells x 8,401 epochs), verified
against the independent time-domain recomputation in tables/tableM_verified_cells.csv:
    RMSE_c      = sqrt(mean_t (est - ref)^2) in mm (estimate = output x sigma_c; reference centred)
    relRMSE_c   = 100 RMSE_c / SD_t(ref_c)       (Methods Sect. 3.5.1, per cell)
Each cell is assigned to one bin by its centre coordinate; bins are [lo, hi). Bins with fewer than N_MIN cells are
listed in the bin table but not plotted (gaps, no interpolation across them). No cell is excluded.

Outputs: tables/tableN_geo_per_cell.csv, tables/tableN_geo_bins.csv, figures_paper/fig_geo_*.{pdf,png}
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

RUN = Path(r'G:/ESMGFZ/Closed-loop Results/patchformer_land_4src_direct_noise_8k2k')
TAB, OUT = RUN / 'tables', RUN / 'figures_paper'
COMP = ['NTAL', 'NTOL', 'HYDL']
COL = {'NTAL': '#0072B2', 'NTOL': '#56B4E9', 'HYDL': '#009E73'}          # Okabe-Ito, as in Fig. 4
MK = {'NTAL': 'o', 'NTOL': 's', 'HYDL': '^'}
LS = {'NTAL': '-', 'NTOL': '--', 'HYDL': '-.'}
N_MIN = 10
BINS = {'lon': np.arange(-180, 181, 10), 'lat': np.arange(-90, 91, 5)}
mpl.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'pdf.fonttype': 42, 'savefig.dpi': 400})

# ---- per-cell table (verified) ------------------------------------------------------------------------------
pc = pd.read_csv(TAB / 'per_cell_metrics.csv')
t = pc[pc.split == 'test'].reset_index(drop=True)
assert len(t) == 11535 and not t.duplicated(['lat', 'lon']).any()
v = pd.read_csv(TAB / 'tableM_verified_cells.csv')
m = t.merge(v, on=['lat', 'lon'], validate='one_to_one')
for c in COMP:
    assert np.allclose(m[f'rmse_mm_{c}'], np.sqrt(m[f'mse_{c}']), rtol=1e-5)
    assert np.allclose(t[f'relrmse_pct_{c}'], 100 * t[f'rmse_mm_{c}'] / t[f'ref_std_mm_{c}'], rtol=1e-5)
    assert t[[f'rmse_mm_{c}', f'relrmse_pct_{c}', f'ref_std_mm_{c}']].notna().all().all()
    assert (t[f'ref_std_mm_{c}'] > 0).all()
cols = ['lat', 'lon'] + [f'{k}_{c}' for c in COMP for k in ('rmse_mm', 'relrmse_pct', 'ref_std_mm')]
cells = t[cols].copy()
for c in COMP:
    cells[f'relrmse_gt100_{c}'] = cells[f'relrmse_pct_{c}'] > 100
cells.to_csv(TAB / 'tableN_geo_per_cell.csv', index=False)

# ---- bin statistics ----------------------------------------------------------------------------------------
rows = []
for ax_name, edges in BINS.items():
    idx = np.digitize(cells[ax_name].values, edges) - 1
    for b in range(len(edges) - 1):
        sel = idx == b
        for c in COMP:
            for metric, col in (('relrmse_pct', f'relrmse_pct_{c}'), ('rmse_mm', f'rmse_mm_{c}')):
                x = cells.loc[sel, col].values
                n = int(sel.sum())
                q = np.quantile(x, [0.25, 0.5, 0.75]) if n else [np.nan] * 3
                rows.append(dict(axis=ax_name, bin_lo=edges[b], bin_hi=edges[b + 1], centre=(edges[b] + edges[b + 1]) / 2,
                                 component=c, metric=metric, n_cells=n, p25=q[0], median=q[1], p75=q[2],
                                 n_relrmse_gt100=int(cells.loc[sel, f'relrmse_gt100_{c}'].sum()),
                                 plotted=n >= N_MIN))
bins = pd.DataFrame(rows)
bins.to_csv(TAB / 'tableN_geo_bins.csv', index=False)


# ---- plotting ----------------------------------------------------------------------------------------------
def deg(x, axis):
    if x == 0:
        return '0°'
    if axis == 'lon' and abs(x) == 180:
        return '180°'
    h = ('E' if x > 0 else 'W') if axis == 'lon' else ('N' if x > 0 else 'S')
    return f'{abs(x):g}°{h}'


def panel(ax, metric, axis):
    for c in COMP:
        d = bins[(bins.axis == axis) & (bins.metric == metric) & (bins.component == c)].copy()
        d.loc[~d.plotted, ['p25', 'median', 'p75']] = np.nan              # gaps, no interpolation
        ax.fill_between(d.centre, d.p25, d.p75, color=COL[c], alpha=0.18, lw=0, step=None)
        ax.plot(d.centre, d['median'], color=COL[c], ls=LS[c], lw=1.1, marker=MK[c], ms=2.8, mew=0)
    lim = (-180, 180) if axis == 'lon' else (-90, 90)
    ticks = np.arange(-180, 181, 60) if axis == 'lon' else np.arange(-90, 91, 30)
    ax.set_xlim(*lim); ax.set_xticks(ticks, [deg(x, axis) for x in ticks])
    ax.set_xlabel('Longitude' if axis == 'lon' else 'Latitude')
    ax.grid(axis='y', color='#E0E0E0', lw=0.5); ax.set_axisbelow(True)


handles = [Line2D([], [], color=COL[c], ls=LS[c], marker=MK[c], ms=3.5, mew=0, lw=1.1, label=c) for c in COMP]
handles.append(Patch(facecolor='#9E9E9E', alpha=0.35, lw=0, label='25th–75th percentile'))
for metric, ylab, name in (('relrmse_pct', 'Median per-cell relative RMSE (%)', 'fig_geo_relrmse_lon_lat'),
                           ('rmse_mm', 'Median per-cell RMSE (mm)', 'fig_geo_rmse_lon_lat')):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True, gridspec_kw=dict(wspace=0.16))
    for ax, axis, lab in zip(axs, ('lon', 'lat'), ('a', 'b')):
        panel(ax, metric, axis)
        ax.set_title(f'({lab})', loc='left', fontweight='bold', fontsize=8.5)
    sub = bins[(bins.metric == metric) & bins.plotted]
    axs[0].set_ylim(0, np.ceil(sub.p75.max() / (20 if metric == 'relrmse_pct' else 0.5)) * (20 if metric == 'relrmse_pct' else 0.5))
    axs[0].set_ylabel(ylab)
    axs[0].yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda y, _: f'{y:g}'))
    fig.legend(handles=handles, loc='upper center', ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.04))
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'{name}.{ext}', bbox_inches='tight')
    plt.close(fig)
    print('->', OUT / f'{name}.pdf')

print('bins not plotted (n < %d):' % N_MIN)
print(bins[~bins.plotted].drop_duplicates(['axis', 'bin_lo'])[['axis', 'bin_lo', 'bin_hi', 'n_cells']].to_string(index=False))

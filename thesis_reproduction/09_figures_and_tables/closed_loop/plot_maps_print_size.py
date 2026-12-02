"""Results rev4 (4 Nov 2026): the test-cell maps of Fig. 5 and Fig. S5 redrawn at print size (6.5 in text width), so
that titles and colour-bar labels remain legible (the v2 versions were drawn 14 in wide and printed at 46%).
Same data (tables/per_cell_metrics.csv, 11,535 test cells), projection, colour maps and colour limits as
plot_consistent_format_figs.py; only figure size, fonts and colour-bar layout differ. No value is recomputed.

  fig5_maps_r_relrmse_test_print    per-cell r and relative RMSE (%)
  figS_amplitude_maps_print         reference standard deviation (mm), RMSE (mm), amplitude ratio
                                    (rows of figS3_maps_reference_amplitude_test_v2 and figS4_maps_rmse_amp_test_v2)
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import cartopy.crs as ccrs, cartopy.feature as cfeature

RUN = Path(r'G:/ESMGFZ/Closed-loop Results/patchformer_land_4src_direct_noise_8k2k')
OUT = RUN / 'figures_paper'
L = ['NTAL', 'NTOL', 'HYDL']
mpl.rcParams.update({'savefig.dpi': 400, 'font.size': 7, 'axes.titlesize': 7.5, 'axes.labelsize': 7,
                     'xtick.labelsize': 6.5, 'pdf.fonttype': 42})


def num(x, _=None):
    """At most two decimals, no trailing zeros, typographic minus."""
    s = f'{x:.2f}'.rstrip('0').rstrip('.')
    s = '0' if s in ('-0', '') else s
    return s.replace('-', '\u2212')


FMT = mpl.ticker.FuncFormatter(num)
cell = pd.read_csv(RUN / 'tables' / 'per_cell_metrics.csv')
test = cell[cell.split == 'test'].reset_index(drop=True)
assert len(test) == 11535
LON_E, LAT_E = np.arange(-180, 181, 1.0), np.arange(90, -91, -1.0)
li = np.rint(89.5 - test.lat.values).astype(int); lj = np.rint(test.lon.values + 179.5).astype(int)


def grid(v):
    g = np.full((180, 360), np.nan); g[li, lj] = v; return g


def draw(fig, pos, v, cmap, vmin, vmax, title, unit, extend):
    ax = fig.add_subplot(*pos, projection=ccrs.Robinson()); ax.set_global()
    ax.add_feature(cfeature.COASTLINE, linewidth=0.25, zorder=2)
    ax.spines['geo'].set_linewidth(0.4)
    m = ax.pcolormesh(LON_E, LAT_E, grid(v), cmap=cmap, vmin=vmin, vmax=vmax, transform=ccrs.PlateCarree(),
                      shading='flat', rasterized=True, zorder=1)
    ax.set_title(title, pad=2)
    cb = plt.colorbar(m, ax=ax, orientation='horizontal', pad=0.03, shrink=0.85, aspect=28, extend=extend)
    cb.ax.xaxis.set_major_formatter(FMT); cb.ax.tick_params(length=2, width=0.4, pad=1); cb.outline.set_linewidth(0.4)
    if unit:
        cb.set_label(unit, labelpad=1)


def save(fig, name):
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'{name}.{ext}', bbox_inches='tight', pad_inches=0.02)
    plt.close(fig); print('->', OUT / f'{name}.png', flush=True)


# Fig. 5
fig = plt.figure(figsize=(6.6, 3.15), layout='constrained')
fig.get_layout_engine().set(w_pad=0.01, h_pad=0.02, wspace=0.01, hspace=0.02)
for j, s in enumerate(L):
    draw(fig, (2, 3, j + 1), test[f'r_{s}'].values, 'viridis', 0.5, 1, f'{s}: correlation $r$', '', 'min')
    draw(fig, (2, 3, j + 4), test[f'relrmse_pct_{s}'].values, 'magma_r', 0, 80, f'{s}: relative RMSE', '%', 'max')
save(fig, 'fig5_maps_r_relrmse_test_print')

# Fig. S5 (colour limits of the reference std and RMSE: 98th percentile, as in the v2 figures)
fig = plt.figure(figsize=(6.6, 4.75), layout='constrained')
fig.get_layout_engine().set(w_pad=0.01, h_pad=0.02, wspace=0.01, hspace=0.02)
for j, s in enumerate(L):
    v = test[f'ref_std_mm_{s}'].values
    draw(fig, (3, 3, j + 1), v, 'cividis', 0, np.percentile(v, 98), f'{s}: reference std', 'mm', 'max')
    e = test[f'rmse_mm_{s}'].values
    draw(fig, (3, 3, j + 4), e, 'Reds', 0, np.percentile(e, 98), f'{s}: RMSE', 'mm', 'max')
    draw(fig, (3, 3, j + 7), test[f'amp_ratio_{s}'].values, 'RdBu_r', 0.6, 1.4, f'{s}: amplitude ratio',
         'estimate std / reference std', 'both')
save(fig, 'figS_amplitude_maps_print')

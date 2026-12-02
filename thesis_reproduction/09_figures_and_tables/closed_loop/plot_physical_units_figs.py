"""Redraws the Results figures whose quantities were computed in the normalized domain, from the millimetre
recomputation of recompute_physical_units.py (tables/tableJ_*), and Fig. 6 from per_cell_metrics.csv.

  fig4_gain_coherence_loadings_mm   gain and coherence from the cell-summed mm spectra (60 log period bins)
  fig6_recovery_vs_variance_ratio_v2 per-cell relative RMSE and r vs the per-cell variance ratio reference / mixed synthetic observation
                                     (dimensionless; identical in mm and in the normalized domain); axis label only changed
  fig8_positional_shift_test_mm     pooled r and amplitude ratio in mm on the 1,000 shift-test cells
  figS1_spectra_loadings_mm         cell-averaged one-sided periodograms in mm^2 per cycle per day
  figS2_error_vs_patch_position_mm  MSE (mm^2) by day within the patch, relative to its patch mean
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

RUN = Path(r'G:/ESMGFZ/Closed-loop Results/patchformer_land_4src_direct_noise_8k2k')
TAB, OUT = RUN / 'tables', RUN / 'figures_paper'
L3 = ['NTAL', 'NTOL', 'HYDL']
COL = {'NTAL': '#1f77b4', 'NTOL': '#17becf', 'HYDL': '#2ca02c'}
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})


def num(x, _=None):
    """At most two decimals, no trailing zeros, typographic minus."""
    s = f'{x:.2f}'.rstrip('0').rstrip('.')
    s = '0' if s in ('-0', '') else s
    return s.replace('-', '−')


def save(fig, name):
    for a in fig.axes:                                  # linear axes only; log axes keep their own labels
        for axis, scale in ((a.xaxis, a.get_xscale()), (a.yaxis, a.get_yscale())):
            if scale == 'linear':
                axis.set_major_formatter(matplotlib.ticker.FuncFormatter(num))
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'{name}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig); print('[fig]', name)


# Fig. 4
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for c in L3:
    d = pd.read_csv(TAB / f'tableJ_coherence_mm_{c}.csv')
    ax[0].plot(d.period_d, d.gain, color=COL[c], label=c, lw=1.5)
    ax[1].plot(d.period_d, d.coherence, color=COL[c], label=c, lw=1.5)
ax[0].axhline(1, color='k', lw=0.8)
ax[0].set_ylabel(r'Gain $|S_{\hat{y}y}|\,/\,S_{yy}$'); ax[1].set_ylabel('Magnitude-squared coherence')
for a in ax:
    a.set_xscale('log'); a.invert_xaxis(); a.set_xlabel('Period (days)'); a.set_ylim(0, 1.05); a.grid(alpha=0.25)
ax[0].legend(loc='lower left')
fig.tight_layout(); save(fig, 'fig4_gain_coherence_loadings_mm')

# Fig. 6
pc = pd.read_csv(TAB / 'per_cell_metrics.csv'); pc = pc[pc.split == 'test']
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for c in L3:
    v = pc[f'var_share_{c}'].values
    q = np.quantile(v, np.linspace(0, 1, 13)); b = np.clip(np.searchsorted(q, v, side='right') - 1, 0, 11)
    xm = [np.median(v[b == k]) for k in range(12)]
    for a, col in zip(ax, (f'relrmse_pct_{c}', f'r_{c}')):
        y = pc[col].values
        med = [np.median(y[b == k]) for k in range(12)]
        lo = [np.quantile(y[b == k], 0.25) for k in range(12)]; hi = [np.quantile(y[b == k], 0.75) for k in range(12)]
        a.plot(xm, med, '-o', ms=3, color=COL[c], label=c); a.fill_between(xm, lo, hi, color=COL[c], alpha=0.15, lw=0)
for a in ax:
    a.set_xscale('log'); a.set_xlabel('Variance ratio: reference / mixed synthetic observation'); a.grid(alpha=0.25)
ax[0].set_yscale('log'); ax[0].set_ylabel('Per-cell relative RMSE (%)'); ax[1].set_ylabel('Per-cell correlation $r$')
ax[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f'{y:g}'))
ax[0].yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f'{y:g}' if y in (20, 30, 40, 60) else ''))
ax[0].legend()
fig.tight_layout(); save(fig, 'fig6_recovery_vs_variance_ratio_v2')

# Fig. 7 (file fig8_*)
sh = pd.read_csv(TAB / 'tableJ_positional_shift_mm.csv'); sh = sh[sh.domain == 'mm']
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
for c in L3:
    d = sh[sh.component == c].sort_values('pe_offset_patches')
    ax[0].plot(32 * d.pe_offset_patches, d.pearson_r, '-o', color=COL[c], label=c)
    ax[1].plot(32 * d.pe_offset_patches, d.amp_ratio, '-o', color=COL[c], label=c)
ax[1].axhline(1, color='k', lw=0.8)
ax[0].set_ylabel('Pooled correlation $r$'); ax[1].set_ylabel('Pooled amplitude ratio')
for a in ax:
    a.set_xticks(32 * np.array([0, 1, 3, 6, 12, 23])); a.set_xlabel('Shift of the positional encoding (days)'); a.grid(alpha=0.25)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.legend(*ax[0].get_legend_handles_labels(), loc='upper center', ncol=3, frameon=False)
save(fig, 'fig8_positional_shift_test_mm')

# Fig. S2 (file figS1_*)
P = pd.read_csv(TAB / 'tableJ_periodograms_mm.csv'); P = P[P.freq_cpd > 0]
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
for a, c in zip(ax, L3):
    f = P.freq_cpd.values
    a.loglog(f, 2 * P[f'ref_{c}'], color='k', lw=0.8, label='reference')
    a.loglog(f, 2 * P[f'est_{c}'], color=COL[c], lw=0.8, label='estimate')
    a.loglog(f, 2 * P[f'err_{c}'], color='#d62728', lw=0.8, label='error')
    for fl in (1 / 365.25, 2 / 365.25):
        a.axvline(fl, color='grey', ls=':', lw=0.7)
    a.set_title(c); a.set_xlabel('Frequency (cycles per day)'); a.set_ylabel('Power (mm$^2$ per cycle per day)'); a.grid(alpha=0.25)
    top = a.secondary_xaxis('top', functions=(lambda x: 1 / np.maximum(x, 1e-12), lambda x: 1 / np.maximum(x, 1e-12)))
    top.set_xlabel('Period (days)')
ax[0].legend()
fig.tight_layout(); save(fig, 'figS1_spectra_loadings_mm')

# Fig. S1 (file figS2_*)
pp = pd.read_csv(TAB / 'tableJ_patch_position_mm.csv')
fig, ax = plt.subplots(figsize=(6, 3.2))
for c in L3:
    ax.plot(pp.day_in_patch, pp[c], '-o', ms=3, color=COL[c], label=c)
ax.axhline(1, color='k', lw=0.8); ax.set_xlabel('Day within the 32-day patch'); ax.set_ylabel('MSE / mean MSE over the patch')
ax.grid(alpha=0.25); ax.legend(loc='upper center')
fig.tight_layout(); save(fig, 'figS2_error_vs_patch_position_mm')

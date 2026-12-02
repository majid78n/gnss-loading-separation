"""Results revision (3 Nov 2026): redraws, from the existing tables only, the figures whose panel layout changed.

  fig_positional_shift_r            pooled r vs positional-encoding shift (left panel of fig8_positional_shift_test_mm)
                                    source: tables/tableJ_positional_shift_mm.csv (domain mm, 1,000 shift-test cells)
  figS_geo_relrmse_lat              median and 25th-75th percentile of per-cell relative RMSE in 5-deg latitude bins
                                    (right panel of fig_geo_relrmse_lon_lat); source: tables/tableN_geo_bins.csv
  figS_recovery_vs_variance_ratio   per-cell relative RMSE, r and amplitude ratio vs the per-cell variance ratio
                                    reference / mixed synthetic observation, 12 equal-population bins of the test cells
                                    (as fig6_recovery_vs_variance_ratio_v2, plus the amplitude-ratio panel);
                                    source: tables/per_cell_metrics.csv
  figS_amplitude_maps               figS3_maps_reference_amplitude_test_v2 stacked above figS4_maps_rmse_amp_test_v2
                                    (images joined, no redrawing)
No value is recomputed. Colours, markers and line styles follow Figs. 4 and 5 (Okabe-Ito).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from scipy.stats import spearmanr

RUN = Path(r'G:/ESMGFZ/Closed-loop Results/patchformer_land_4src_direct_noise_8k2k')
TAB, OUT = RUN / 'tables', RUN / 'figures_paper'
COMP = ['NTAL', 'NTOL', 'HYDL']
COL = {'NTAL': '#0072B2', 'NTOL': '#56B4E9', 'HYDL': '#009E73'}
MK = {'NTAL': 'o', 'NTOL': 's', 'HYDL': '^'}
LS = {'NTAL': '-', 'NTOL': '--', 'HYDL': '-.'}
mpl.rcParams.update({'font.size': 7.5, 'axes.labelsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'savefig.dpi': 400})


def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'{name}.{ext}', bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)
    print('->', OUT / f'{name}.png')


def gfmt(y, _=None):
    s = f'{y:.2f}'.rstrip('0').rstrip('.')
    return ('0' if s in ('-0', '') else s).replace('-', '\u2212')


# ---------------------------------------------------------------- positional shift, correlation only
sh = pd.read_csv(TAB / 'tableJ_positional_shift_mm.csv'); sh = sh[sh.domain == 'mm']
fig, ax = plt.subplots(figsize=(3.5, 2.5))
for c in COMP:
    d = sh[sh.component == c].sort_values('pe_offset_patches')
    ax.plot(32 * d.pe_offset_patches, d.pearson_r, color=COL[c], ls=LS[c], marker=MK[c], ms=3.5, lw=1.1, label=c)
ax.set_xticks(32 * np.array([0, 1, 3, 6, 12, 23]))
ax.set_xlabel('Shift of the positional encoding (days)'); ax.set_ylabel('Pooled correlation $r$')
ax.set_ylim(-0.05, 1.0); ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(gfmt))
ax.axhline(0, color='0.6', lw=0.5)
ax.grid(color='#E6E6E6', lw=0.5); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=7, loc='upper right')
save(fig, 'fig_positional_shift_r')

# ---------------------------------------------------------------- positional shift, correlation and amplitude ratio
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5))
for c in COMP:
    d = sh[sh.component == c].sort_values('pe_offset_patches')
    for a, col in zip(axs, ('pearson_r', 'amp_ratio')):
        a.plot(32 * d.pe_offset_patches, d[col], color=COL[c], ls=LS[c], marker=MK[c], ms=3.5, lw=1.1, label=c)
for a, lab, yl in zip(axs, 'ab', ('Pooled correlation $r$', 'Pooled amplitude ratio')):
    a.set_xticks(32 * np.array([0, 1, 3, 6, 12, 23]))
    a.set_xlabel('Shift of the positional encoding (days)'); a.set_ylabel(yl)
    a.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(gfmt))
    a.grid(color='#E6E6E6', lw=0.5); a.set_axisbelow(True)
    a.set_title(f'({lab})', loc='left', fontweight='bold', fontsize=8)
axs[0].set_ylim(-0.05, 1.0); axs[0].axhline(0, color='0.6', lw=0.5)
axs[1].set_ylim(0.3, 1.05); axs[1].axhline(1, color='k', lw=0.6)
axs[0].legend(frameon=False, fontsize=7, loc='upper right')
fig.tight_layout(w_pad=1.5)
save(fig, 'fig_positional_shift_r_amp')

# ---------------------------------------------------------------- latitude profile only
gb = pd.read_csv(TAB / 'tableN_geo_bins.csv')
gb = gb[(gb.axis == 'lat') & (gb.metric == 'relrmse_pct') & gb.plotted]
fig, ax = plt.subplots(figsize=(3.6, 2.6))
for c in COMP:
    d = gb[gb.component == c].sort_values('centre')
    # gaps where bins were not plotted (fewer than 10 cells): break the line
    full = pd.DataFrame({'centre': np.arange(-87.5, 90, 5)}).merge(d, on='centre', how='left')
    ax.fill_between(full.centre, full.p25, full.p75, color=COL[c], alpha=0.18, lw=0)
    ax.plot(full.centre, full['median'], color=COL[c], ls=LS[c], marker=MK[c], ms=2.8, mew=0, lw=1.1, label=c)
ax.set_xlim(-90, 90); ax.set_xticks(np.arange(-90, 91, 30))
ax.set_xticklabels([f'{abs(x)}\u00b0{"S" if x < 0 else ("N" if x > 0 else "")}' for x in np.arange(-90, 91, 30)])
ax.set_ylim(0, 120); ax.set_xlabel('Latitude'); ax.set_ylabel('Per-cell relative RMSE (%)')
ax.grid(axis='y', color='#E6E6E6', lw=0.5); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=7, ncol=3, loc='upper center')
save(fig, 'figS_geo_relrmse_lat')

# ---------------------------------------------------------------- variance ratio: relative RMSE, r, amplitude ratio
pc = pd.read_csv(TAB / 'per_cell_metrics.csv'); pc = pc[pc.split == 'test']
assert len(pc) == 11535
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.4))
for c in COMP:
    v = pc[f'var_share_{c}'].values
    q = np.quantile(v, np.linspace(0, 1, 13)); b = np.clip(np.searchsorted(q, v, side='right') - 1, 0, 11)
    xm = [np.median(v[b == k]) for k in range(12)]
    for a, col in zip(axs, (f'relrmse_pct_{c}', f'r_{c}', f'amp_ratio_{c}')):
        y = pc[col].values
        med = [np.median(y[b == k]) for k in range(12)]
        lo = [np.quantile(y[b == k], 0.25) for k in range(12)]; hi = [np.quantile(y[b == k], 0.75) for k in range(12)]
        a.fill_between(xm, lo, hi, color=COL[c], alpha=0.15, lw=0)
        a.plot(xm, med, color=COL[c], ls=LS[c], marker=MK[c], ms=3, lw=1.1, label=c)
    print(c, 'Spearman(ratio, rel. RMSE) %.2f, (ratio, r) %.2f, (ratio, amp. ratio) %.2f' % (
        spearmanr(v, pc[f'relrmse_pct_{c}'])[0], spearmanr(v, pc[f'r_{c}'])[0], spearmanr(v, pc[f'amp_ratio_{c}'])[0]))
for a, lab, yl in zip(axs, 'abc', ('Per-cell relative RMSE (%)', 'Per-cell correlation $r$', 'Per-cell amplitude ratio')):
    a.set_xscale('log'); a.set_xlabel('Variance ratio: reference /\nsynthetic observation')
    a.set_ylabel(yl); a.grid(color='#E6E6E6', lw=0.5); a.set_axisbelow(True)
    a.set_title(f'({lab})', loc='left', fontweight='bold', fontsize=8)
axs[0].set_yscale('log')
axs[0].yaxis.set_major_formatter(mpl.ticker.FuncFormatter(gfmt))
axs[0].yaxis.set_minor_formatter(mpl.ticker.FuncFormatter(lambda y, _: gfmt(y) if y in (20, 30, 40, 60) else ''))
axs[1].yaxis.set_major_formatter(mpl.ticker.FuncFormatter(gfmt))
axs[2].axhline(1, color='k', lw=0.6); axs[2].yaxis.set_major_formatter(mpl.ticker.FuncFormatter(gfmt))
axs[0].legend(frameon=False, fontsize=7)
fig.tight_layout(w_pad=1.0)
save(fig, 'figS_recovery_vs_variance_ratio')

# ---------------------------------------------------------------- amplitude maps: S3 above S4 (images joined)
a = Image.open(OUT / 'figS3_maps_reference_amplitude_test_v2.png').convert('RGB')
b = Image.open(OUT / 'figS4_maps_rmse_amp_test_v2.png').convert('RGB')
assert a.width == b.width
m = Image.new('RGB', (a.width, a.height + b.height), 'white')
m.paste(a, (0, 0)); m.paste(b, (0, a.height))
m.save(OUT / 'figS_amplitude_maps.png', dpi=(300, 300))
print('->', OUT / 'figS_amplitude_maps.png', m.size)

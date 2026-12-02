"""Figure 5 (Results Sect. 4.3), revised display of the unchanged spectral diagnostics in tables/tableJ_coherence_mm_*.csv
(written by recompute_physical_units.py; test split, 11,535 cells, series in mm).

Definitions used by the computation (per component, summed over all test cells and over the Fourier frequencies of a
logarithmic period bin; F = rFFT of the centred reference y or the estimate yhat, both in mm):
    S_yhat_y = sum F_yhat conj(F_y),  S_yy = sum |F_y|^2,  S_yhat_yhat = sum |F_yhat|^2
    gain      = |S_yhat_y| / S_yy
    coherence = |S_yhat_y|^2 / (S_yhat_yhat S_yy)          (magnitude-squared coherence; both dimensionless)
60 logarithmic bins between 2 and 8,401 days; bins without a Fourier frequency are skipped.

Display changes relative to fig4_gain_coherence_loadings_mm (kept unchanged):
  * a marker at every bin, so that the sparse long-period bins (1-2 Fourier frequencies above ~450 d) are visible
  * gain drawn faint where the coherence of the same bin is below 0.5, where it does not describe an amplitude response
  * dotted vertical lines at the Table 4 band limits (7, 30, 120, 400 d) and ticks at these periods
  * Okabe-Ito colours, line styles and markers as in Figs. 4 and 6-8; panel labels (a), (b); shared legend
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

RUN = Path(r'G:/ESMGFZ/Closed-loop Results/patchformer_land_4src_direct_noise_8k2k')
TAB, OUT = RUN / 'tables', RUN / 'figures_paper'
COMP = ['NTAL', 'NTOL', 'HYDL']
COL = {'NTAL': '#0072B2', 'NTOL': '#56B4E9', 'HYDL': '#009E73'}
MK = {'NTAL': 'o', 'NTOL': 's', 'HYDL': '^'}
LS = {'NTAL': '-', 'NTOL': '--', 'HYDL': '-.'}
BAND_LIMITS = [7, 30, 120, 400]
COH_MIN = 0.5
mpl.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'pdf.fonttype': 42, 'savefig.dpi': 400})

fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=0.25))
for c in COMP:
    d = pd.read_csv(TAB / f'tableJ_coherence_mm_{c}.csv').sort_values('period_d', ascending=False)
    p, g, k = d.period_d.values, d.gain.values, d.coherence.values
    ok = k >= COH_MIN
    # gain: faint everywhere, solid where the coherence of the same bin is >= COH_MIN
    ax.plot(p, g, color=COL[c], ls=LS[c], lw=0.8, alpha=0.35)
    ax.plot(p, np.where(ok, g, np.nan), color=COL[c], ls=LS[c], lw=1.2)
    ax.plot(p[ok], g[ok], ls='none', marker=MK[c], ms=2.6, mew=0, color=COL[c])
    ax.plot(p[~ok], g[~ok], ls='none', marker=MK[c], ms=2.6, mew=0, color=COL[c], alpha=0.35)
    bx.plot(p, k, color=COL[c], ls=LS[c], lw=1.2, marker=MK[c], ms=2.6, mew=0)
ax.axhline(1, color='k', lw=0.6)
bx.axhline(COH_MIN, color='#9E9E9E', lw=0.6, ls=':')
ticks = [2, 7, 30, 120, 400, 2000, 8000]
for a, lab, yl in ((ax, '(a)', 'Gain $|S_{\\hat{y}y}|/S_{yy}$'), (bx, '(b)', 'Magnitude-squared coherence')):
    a.set_xscale('log'); a.set_xlim(9000, 1.8); a.set_ylim(0, 1.08)
    for b in BAND_LIMITS:
        a.axvline(b, color='#BDBDBD', lw=0.5, ls=':', zorder=0)
    a.set_xticks(ticks, [f'{t:g}' for t in ticks]); a.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    a.set_xlabel('Period (days)'); a.set_ylabel(yl)
    a.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda y, _: f'{y:g}'))
    a.grid(axis='y', color='#EEEEEE', lw=0.5); a.set_axisbelow(True)
    a.set_title(lab, loc='left', fontweight='bold', fontsize=8.5)
handles = [Line2D([], [], color=COL[c], ls=LS[c], marker=MK[c], ms=3.5, mew=0, lw=1.2, label=c) for c in COMP]
handles.append(Line2D([], [], color='#7F7F7F', lw=0.8, alpha=0.4, label=f'gain where coherence < {COH_MIN:g}'))
fig.legend(handles=handles, loc='upper center', ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.05))
for ext in ('pdf', 'png'):
    fig.savefig(OUT / f'fig5_gain_coherence_loadings_mm_v2.{ext}', bbox_inches='tight')
print('->', OUT / 'fig5_gain_coherence_loadings_mm_v2.pdf')

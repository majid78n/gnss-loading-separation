"""Results rev (26 Nov 2026): plot_compensation_fig_v3.py split into two single-panel figures after the
supervisor's review. Panel (a) stays as Fig. 4 (main text); panel (b) moves to the supplement as Fig. S2.
Plotting code, data, colours and fonts are unchanged from v3; only the panel letters are removed.
PNG only (no PDF output). Writes figures_paper/fig04_reconstruction_attribution_v4.png and
figures_paper/figS2_reconstruction_percell_v4.png. v3 and its outputs are kept unchanged.
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

RUN = Path(r'G:/ESMGFZ/Closed-loop Results/patchformer_land_4src_direct_noise_8k2k')
TAB, OUT = RUN / 'tables', RUN / 'figures_paper'
COL = {'NTAL': '#0072B2', 'NTOL': '#56B4E9', 'HYDL': '#009E73', 'Noise': '#E69F00'}   # Okabe-Ito
SUB, NEG_EDGE, REC = '#BDBDBD', '#4D4D4D', '#000000'
mpl.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7.5,
                     'ytick.labelsize': 7.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'pdf.fonttype': 42, 'savefig.dpi': 400, 'hatch.linewidth': 0.6})


def num(x, signed=False):
    s = f'{abs(x):.2f}'.rstrip('0').rstrip('.')
    s = '0' if s == '' else s
    if signed:
        return ('+' if x >= 0 else '\u2212') + s
    return ('\u2212' if x < 0 and s != '0' else '') + s


v = pd.read_csv(TAB / 'tableM_verified_pooled.csv').set_index('quantity')['value']
cells = pd.read_csv(TAB / 'tableM_verified_cells.csv')
assert len(cells) == int(v['n_cells']) and np.isfinite(cells.ratio_recon_to_L).all()
sum_mse, sum_cross, rec = v['sum_channel_mse'], v['sum_cross_terms'], v['mse_recon_direct']
assert abs(sum_mse + sum_cross - rec) < 1e-9 * sum_mse                      # identity closes

steps = [('NTAL', v['mse_NTAL'], 'pos', COL['NTAL']), ('NTOL', v['mse_NTOL'], 'pos', COL['NTOL']),
         ('HYDL', v['mse_HYDL'], 'pos', COL['HYDL']), ('Synthetic noise', v['mse_Noise'], 'pos', COL['Noise']),
         ('Sum', sum_mse, 'sub', SUB),
         ('HYDL × synthetic noise', v['cross_HYDL_Noise'], 'neg', None),
         ('NTAL × synthetic noise', v['cross_NTAL_Noise'], 'neg', None),
         ('NTOL × synthetic noise', v['cross_NTOL_Noise'], 'neg', None),
         ('Loading pairs', v['cross_loading_pairs'], 'neg', None),
         ('Reconstruction', rec, 'res', REC)]
assert abs(sum(s[1] for s in steps if s[2] == 'neg') - sum_cross) < 1e-12

figA, ax = plt.subplots(figsize=(4.95, 3.1))
# (a) signed waterfall
level, W = 0.0, 0.68
tops = []
for k, (lab, val, kind, col) in enumerate(steps):
    if kind == 'pos':
        ax.bar(k, val, bottom=level, width=W, color=col, edgecolor='none')
        ax.text(k, level + val + 0.12, num(val, signed=True), ha='center', va='bottom', fontsize=7)
        level += val
    elif kind == 'sub' or kind == 'res':
        ax.bar(k, val, width=W, color=col, edgecolor='none')
        ax.text(k, val + 0.12, num(val), ha='center', va='bottom', fontsize=7.5, fontweight='bold')
        level = val
    else:                                                    # negative step: drawn downward from the running level
        ax.bar(k, val, bottom=level, width=W, facecolor='white', edgecolor=NEG_EDGE, hatch='//////', lw=0.6)
        ax.text(k, level + 0.12, num(val, signed=True), ha='center', va='bottom', fontsize=7)
        level += val
    tops.append(level)
for k in range(len(steps) - 1):                              # connectors at the running level
    ax.plot([k + W / 2, k + 1 - W / 2], [tops[k], tops[k]], color='#808080', lw=0.5, ls=(0, (2, 2)))
ax.set_xticks(range(len(steps)), [s[0] for s in steps], fontsize=7, rotation=35, ha='right',
              rotation_mode='anchor')
ax.tick_params(axis='x', length=0, pad=3)
ax.set_xlim(-0.6, len(steps) - 0.4); ax.set_ylim(0, sum_mse * 1.1)
ax.set_ylabel('Pooled MSE contribution (mm²)')
ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda y, _: num(y)))
# group labels below the tick labels, with thin rules spanning each group
for x0, x1, txt in ((-0.34, 3.34, 'channel MSEs'),
                    (4.66, 8.34, f'pairwise cross terms, sum {num(sum_cross)}')):
    ax.annotate('', xy=(x0, -0.48), xytext=(x1, -0.48), xycoords=('data', 'axes fraction'),
                textcoords=('data', 'axes fraction'), arrowprops=dict(arrowstyle='-', lw=0.6, color='#4D4D4D'),
                annotation_clip=False)
    ax.text((x0 + x1) / 2, -0.5, txt, transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=7)

figA.savefig(OUT / 'fig04_reconstruction_attribution_v4.png', bbox_inches='tight')

fig, bx = plt.subplots(figsize=(3.55, 3.1))
# (b) per cell
xL, yR = cells.mse_L.values, cells.mse_recon.values
xlo, xhi = 0.3, 300.0                                       # covers all cells (MSE(L_c) 0.41-158 mm^2)
ylo, yhi = 0.02, 10.0                                       # (MSE(r_c) 0.025-5.3 mm^2)
inside = (xL >= xlo) & (xL <= xhi) & (yR >= ylo) & (yR <= yhi)
hb = bx.hexbin(xL, yR, xscale='log', yscale='log', gridsize=(34, 22), extent=(np.log10(xlo), np.log10(xhi),
               np.log10(ylo), np.log10(yhi)), cmap='Greys', mincnt=1, norm=LogNorm(vmin=1), linewidths=0.2,
               edgecolors='face')
for f, ls in ((1, '-'), (0.1, '--'), (0.01, ':')):
    xs = np.array([xlo, xhi])
    bx.plot(xs, f * xs, color='#CC79A7', lw=0.8, ls=ls)
for f, (xt, yt, ha) in ((1, (0.36, 1.7, 'left')), (0.1, (61, 7, 'right')), (0.01, (190, 3.2, 'right'))):
    bx.text(xt, yt, f'ratio {num(f)}' if f == 1 else num(f), color='#CC79A7', fontsize=7, ha=ha, va='center')
bx.set_xlim(xlo, xhi); bx.set_ylim(ylo, yhi)
bx.set_xlabel('MSE of summed loading error (mm²)'); bx.set_ylabel('Reconstruction MSE (mm²)')
q = v[['ratio_p05', 'ratio_median', 'ratio_p95']].values
print(f'median R_c = {num(q[1])} (5-95%: {num(q[0])}-{num(q[2])}); reported in the caption, not in the panel')
cb = fig.colorbar(hb, ax=bx, pad=0.03, fraction=0.06)
cb.set_label('Test cells per bin', fontsize=7.5); cb.ax.tick_params(labelsize=7)
cb.ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda y, _: f'{y:g}'))

fig.savefig(OUT / 'figS2_reconstruction_percell_v4.png', bbox_inches='tight')
print('->', OUT / 'fig04_reconstruction_attribution_v4.png', OUT / 'figS2_reconstruction_percell_v4.png')

"""Fig. S1 (example series of the highest, median and lowest test cell by mean per-cell r), redrawn with larger
fonts for print. Same cells, data, model and annotations as figS5_examples_loadings_mm_v2 in
plot_consistent_format_figs.py; only the canvas size and the font sizes change (canvas 10.5 x 7.4 in instead of
15 x 7.2 in, so that the fonts stay legible when the figure is scaled to the text width). PNG only.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

sys.path.insert(0, r'G:\ESMGFZ\Closed-loop Results')
from plot_hist_pred_true import read_test_cells, RUN, CKPT
sys.path.insert(0, r'G:\Focus_Meeting')
from run_real_gnss_separation_2models import PatchFormer, ARCH

OUT = RUN / 'figures_paper'
L = ['NTAL', 'NTOL', 'HYDL']
COL = {'NTAL': '#1f77b4', 'NTOL': '#17a2b8', 'HYDL': '#2ca02c'}
mpl.rcParams.update({'savefig.dpi': 300, 'font.size': 12, 'axes.titlesize': 12.5, 'axes.labelsize': 12.5,
                     'xtick.labelsize': 11.5, 'ytick.labelsize': 11.5, 'legend.fontsize': 11.5})


def num(x, _=None):
    """At most two decimals, no trailing zeros, typographic minus."""
    s = f'{x:.2f}'.rstrip('0').rstrip('.')
    s = '0' if s in ('-0', '') else s
    return s.replace('-', '\u2212')


FMT = mpl.ticker.FuncFormatter(num)
cell = pd.read_csv(RUN / 'tables' / 'per_cell_metrics.csv')
test = cell[cell.split == 'test'].reset_index(drop=True)
assert len(test) == 11535
li = np.rint(89.5 - test.lat.values).astype(int); lj = np.rint(test.lon.values + 179.5).astype(int)

m = test[[f'r_{s}' for s in L]].mean(1).sort_values()
pick = [('Highest', m.index[-1]), ('Median', m.index[len(m) // 2]), ('Lowest', m.index[0])]
idx = np.array([k for _, k in pick])
g = read_test_cells(li[idx], lj[idx])                                  # (3, 4, T) metres
model = PatchFormer(4, **ARCH); model.load_state_dict(torch.load(CKPT, map_location='cpu', weights_only=False)); model.eval()
x = g.sum(1); sd = x.std(1, keepdims=True) + 1e-6
xn = ((x - x.mean(1, keepdims=True)) / sd)[:, None].astype(np.float32)
with torch.no_grad():
    pn = model(torch.from_numpy(xn)).numpy().astype(np.float64)
est = pn * sd[:, :, None] * 1e3
ref = (g - g.mean(2, keepdims=True)).astype(np.float64) * 1e3
t = pd.date_range('2000-01-01', periods=g.shape[-1], freq='D')


def ll(lat, lon):
    return f'{abs(lat):g}\u00b0 {"N" if lat >= 0 else "S"}, {abs(lon):g}\u00b0 {"E" if lon >= 0 else "W"}'


fig = plt.figure(figsize=(10.5, 7.8), layout='constrained')
sub = fig.subfigures(1, 3, wspace=0.02)
for c, (lab, k) in enumerate(pick):
    row = test.loc[k]
    sub[c].suptitle(f'{lab} (mean $r$ = {num(m[k])})\n{ll(row.lat, row.lon)}', fontsize=12.5)
    axc = sub[c].subplots(3, 1, sharex=True)
    for r_, s in enumerate(L):
        a = axc[r_]
        a.plot(t, ref[c, r_], color='k', lw=0.6, label='reference')
        a.plot(t, est[c, r_], color=COL[s], lw=0.6, alpha=0.85, label='estimate')
        a.set_title(f'$r$ = {num(row[f"r_{s}"])}, rel. RMSE = {row[f"relrmse_pct_{s}"]:.0f}%',
                    loc='left', fontsize=11, pad=3)
        a.yaxis.set_major_formatter(FMT); a.yaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
        a.grid(alpha=0.25)
        a.spines[['top', 'right']].set_visible(False)
        a.xaxis.set_major_locator(mdates.YearLocator(5, month=1, day=1))
        a.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        if c == 0:
            a.set_ylabel(f'{s} (mm)')
    rr = [np.corrcoef(est[c, j], ref[c, j])[0, 1] for j in range(3)]
    print(lab, ll(row.lat, row.lon), np.round(rr, 3), row[[f'r_{s}' for s in L]].round(3).tolist(), flush=True)
from matplotlib.lines import Line2D
hd = [Line2D([], [], color='k', lw=1.8, label='reference')] + \
     [Line2D([], [], color=COL[s], lw=1.8, label=f'{s} estimate') for s in L]
fig.legend(handles=hd, loc='outside lower center', ncol=4, frameon=False)
fig.savefig(OUT / 'figS1_example_series_largefont.png', bbox_inches='tight')
print('->', OUT / 'figS1_example_series_largefont.png', flush=True)

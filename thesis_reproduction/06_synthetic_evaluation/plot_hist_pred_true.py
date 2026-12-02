"""Histograms of predicted vs true NTAL, NTOL and HYDL values (mm), pooled over all test cells and days.

Closed loop, final model (best_patchformer_land_4src_direct_noise_8k2k.pt), exactly the evaluation of
gnss_1d_patchformer_closed_loop_final.ipynb: input = NTAL + NTOL + HYDL + synthetic noise, per-cell normalization
(Eqs. 11-12), full 8,401-day series; true = reference minus its cell mean; both converted to mm with sigma_k.
Test cells are taken from tables/cell_split.csv. As a check, the per-cell reference std and RMSE are compared with
tables/per_cell_metrics.csv.

Outputs (figures_paper): hist_pred_vs_true_test.png / _logy.png, and the counts in tables/hist_pred_vs_true_test.csv
Run again with "plot" to redraw from that CSV without inference.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import netCDF4, torch
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, r'G:\Focus_Meeting')
from run_real_gnss_separation_2models import PatchFormer, ARCH

RUN = Path(r'G:/ESMGFZ/Closed-loop Results/patchformer_land_4src_direct_noise_8k2k')
CKPT = RUN / 'best_patchformer_land_4src_direct_noise_8k2k.pt'
FILES = [Path(r'G:/ESMGFZ/UNET/NTAL_1deg.nc'), Path(r'G:/ESMGFZ/UNET/NTOL_1deg.nc'), Path(r'G:/ESMGFZ/UNET/HYDL_1deg.nc'),
         Path(r'G:/ESMGFZ/DAILY_VERTICAL_1deg/Noise_1deg_Hector_direct_rechunked.nc')]
LOAD = ['NTAL', 'NTOL', 'HYDL']
COLOR = {'NTAL': '#1f77b4', 'NTOL': '#17becf', 'HYDL': '#2ca02c'}
NBINS, CHUNK, BATCH = 200, 512, 64
HIST_CSV = RUN / 'tables' / 'hist_pred_vs_true_test.csv'
ERR_CSV = RUN / 'tables' / 'hist_pred_error_test.csv'
OUT = RUN / 'figures_paper'


def read_test_cells(li, lj, block=512):
    # (n, 4, L) float32 in metres; files are chunked (64 days, full grid), so each is read once in time blocks.
    out = None
    for j, f in enumerate(FILES):
        ds = netCDF4.Dataset(f)
        v = ds['up'] if 'up' in ds.variables else ds['noise']
        scale = 1e-3 if getattr(v, 'units', 'm') == 'mm' else 1.0
        if out is None:
            out = np.empty((len(li), 4, v.shape[0]), np.float32)
        for t0 in range(0, v.shape[0], block):
            blk = np.ma.filled(v[t0:t0 + block], np.nan).astype(np.float32)
            out[:, j, t0:t0 + blk.shape[0]] = blk[:, li, lj].T * scale
        ds.close()
        print(f'[data] read {f.name}', flush=True)
    return out


def run():
    split = pd.read_csv(RUN / 'tables' / 'cell_split.csv')
    test = split[split.split == 'test'].reset_index(drop=True)
    li = np.rint(89.5 - test.lat.values).astype(int); lj = np.rint(test.lon.values + 179.5).astype(int)
    print(f'[data] {len(test)} test cells', flush=True)
    tg = read_test_cells(li, lj)
    assert np.isfinite(tg).all()

    model = PatchFormer(4, **ARCH)
    model.load_state_dict(torch.load(CKPT, map_location='cpu', weights_only=False))
    model.eval()

    # bins from the true values: symmetric, covering the 0.01-99.99 percentiles
    edges = {}
    for k, c in enumerate(LOAD):
        sub = (tg[::7, k] - tg[::7, k].mean(1, keepdims=True)) * 1e3
        lim = float(np.max(np.abs(np.percentile(sub, [0.01, 99.99]))))
        edges[c] = np.linspace(-lim, lim, NBINS + 1)
    H = {(c, w): np.zeros(NBINS + 2, np.int64) for c in LOAD for w in ('true', 'pred', 'err')}   # + under/overflow
    mom = {(c, w): np.zeros(3) for c in LOAD for w in ('true', 'pred', 'err')}                    # n, sum, sum of sq.
    chk = []

    with torch.no_grad():
        for i in range(0, len(tg), CHUNK):
            g = tg[i:i + CHUNK]                                                       # float32, as in the notebook
            x = g.sum(1)
            sd = x.std(1, keepdims=True) + 1e-6
            xn = ((x - x.mean(1, keepdims=True)) / sd)[:, None].astype(np.float32)
            pn = np.concatenate([model(torch.from_numpy(xn[b:b + BATCH])).numpy() for b in range(0, len(xn), BATCH)])
            mm = sd[:, None].astype(np.float64) * 1e3
            tn = (g[:, :3] - g[:, :3].mean(2, keepdims=True)) / sd[:, None]
            true = tn.astype(np.float64) * mm                                         # (n, 3, L) mm
            pred = pn[:, :3].astype(np.float64) * mm
            err = pred - true
            chk.append(np.c_[true.std(2), np.sqrt((err ** 2).mean(2))])
            if i == 0:                         # error bins from the first chunk: symmetric, 1.5 x the 0.01-99.99 range
                for k, c in enumerate(LOAD):
                    lim = 1.5 * float(np.max(np.abs(np.percentile(err[:, k], [0.01, 99.99]))))
                    edges[c, 'err'] = np.linspace(-lim, lim, NBINS + 1)
            for k, c in enumerate(LOAD):
                for w, a in (('true', true[:, k]), ('pred', pred[:, k]), ('err', err[:, k])):
                    e = edges[c, 'err'] if w == 'err' else edges[c]
                    idx = np.clip(np.searchsorted(e, a.ravel(), side='right'), 0, NBINS + 1)
                    H[c, w] += np.bincount(idx, minlength=NBINS + 2)
                    mom[c, w] += [a.size, a.sum(), (a ** 2).sum()]
            print(f'[infer] {min(i + CHUNK, len(tg))}/{len(tg)}', flush=True)

    # consistency with the saved per-cell metrics of the Colab run
    chk = np.concatenate(chk)
    pc = pd.read_csv(RUN / 'tables' / 'per_cell_metrics.csv').merge(test[['lat', 'lon']], on=['lat', 'lon'], how='right')
    for k, c in enumerate(LOAD):
        d_sd = np.abs(chk[:, k] / pc[f'ref_std_mm_{c}'] - 1).max()
        d_rm = np.abs(chk[:, 3 + k] / pc[f'rmse_mm_{c}'] - 1).max()
        print(f'[check] {c}: max rel. diff to per_cell_metrics: ref std {d_sd:.1e}, RMSE {d_rm:.1e}')

    rows = []
    for c in LOAD:
        e = edges[c]
        for b in range(NBINS):
            rows.append(dict(component=c, lo=e[b], hi=e[b + 1], true=H[c, 'true'][b + 1], pred=H[c, 'pred'][b + 1]))
        for w in ('true', 'pred'):
            n, s, ss = mom[c, w]
            print(f'[stats] {c} {w}: pooled std {np.sqrt(ss / n - (s / n) ** 2):.3f} mm, '
                  f'outside bins {(H[c, w][0] + H[c, w][-1]) / n:.2e}')
        std = {w: np.sqrt(mom[c, w][2] / mom[c, w][0] - (mom[c, w][1] / mom[c, w][0]) ** 2) for w in ('true', 'pred')}
        rows.append(dict(component=c, lo=np.nan, hi=np.nan, **std))                    # row with lo = NaN: pooled std (mm)
    df = pd.DataFrame(rows)
    df.to_csv(HIST_CSV, index=False)

    rows = []
    for c in LOAD:
        e = edges[c, 'err']
        n, s, ss = mom[c, 'err']
        out = (H[c, 'err'][0] + H[c, 'err'][-1]) / n
        print(f'[stats] {c} error: mean {s / n:+.4f} mm, RMSE {np.sqrt(ss / n):.3f} mm, outside bins {out:.2e}')
        for b in range(NBINS):
            rows.append(dict(component=c, lo=e[b], hi=e[b + 1], count=H[c, 'err'][b + 1]))
        rows.append(dict(component=c, lo=np.nan, hi=np.nan, count=n, mean=s / n, rmse=np.sqrt(ss / n),
                         std=np.sqrt(ss / n - (s / n) ** 2), ref_std=df[(df.component == c) & df.lo.isna()].true.iloc[0]))
    pd.DataFrame(rows).to_csv(ERR_CSV, index=False)
    return df


def plot(df, logy):
    mpl.rcParams.update({'savefig.dpi': 300, 'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9,
                         'legend.fontsize': 8, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), layout='constrained')
    for ax, c in zip(axs, LOAD):
        d = df[(df.component == c) & df.lo.notna()]
        std = df[(df.component == c) & df.lo.isna()].iloc[0]
        w = (d.hi - d.lo).values
        mid = 0.5 * (d.lo + d.hi).values
        for col, lab, kw in (('true', f'true (std {std.true:.2f} mm)', dict(color='0.6', alpha=0.6)),
                             ('pred', f'predicted (std {std.pred:.2f} mm)', dict(color=COLOR[c], alpha=0.45))):
            dens = d[col].values / (d[col].sum() * w)
            ax.fill_between(mid, dens, step='mid', label=lab, linewidth=0, **kw)
            ax.step(mid, dens, where='mid', color=kw['color'] if col == 'pred' else '0.35', lw=0.8)
        ax.set_title(c)
        ax.set_xlabel('vertical displacement (mm)')
        ax.set_xlim(d.lo.min(), d.hi.max())
        if logy:
            ax.set_yscale('log')
        ax.legend(loc='upper right', frameon=False)
    axs[0].set_ylabel('probability density (1/mm)')
    n_txt = '11,535 test cells x 8,401 days'
    fig.suptitle(f'Predicted vs true values, closed-loop test cells ({n_txt})', fontsize=11)
    name = 'hist_pred_vs_true_test' + ('_logy' if logy else '')
    fig.savefig(OUT / f'{name}.png', bbox_inches='tight')
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight')
    plt.close(fig)
    print('->', OUT / f'{name}.png')


def plot_error(de, logy):
    # Histogram of prediction error (predicted - true, mm), with a Gaussian of the same mean and std for reference.
    mpl.rcParams.update({'savefig.dpi': 300, 'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9,
                         'legend.fontsize': 8, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), layout='constrained')
    for ax, c in zip(axs, LOAD):
        d = de[(de.component == c) & de.lo.notna()]
        st = de[(de.component == c) & de.lo.isna()].iloc[0]
        w, mid = (d.hi - d.lo).values, 0.5 * (d.lo + d.hi).values
        dens = d['count'].values / (st['count'] * w)
        ax.fill_between(mid, dens, step='mid', color=COLOR[c], alpha=0.45, linewidth=0,
                        label=f"RMSE {st.rmse:.2f} mm ({100 * st.rmse / st.ref_std:.0f}% of true std)\nmean {st['mean']:+.4f} mm")
        ax.step(mid, dens, where='mid', color=COLOR[c], lw=0.8)
        g = np.exp(-0.5 * ((mid - st['mean']) / st['std']) ** 2) / (st['std'] * np.sqrt(2 * np.pi))
        ax.plot(mid, g, 'k--', lw=0.8, label='Gaussian, same mean and std')
        ax.axvline(0, color='0.3', lw=0.6)
        ax.set_title(c)
        ax.set_xlabel('prediction error, predicted − true (mm)')
        if logy:
            ax.set_xlim(d.lo.min(), d.hi.max())
            ax.set_yscale('log')
            ax.set_ylim(max(dens[dens > 0].min(), 1e-7), dens.max() * 20)
        else:                                  # linear: central 99.8% of the errors
            cdf = np.cumsum(d['count'].values) / st['count']
            lim = max(abs(d.lo.values[np.searchsorted(cdf, 0.001)]), abs(d.hi.values[np.searchsorted(cdf, 0.999)]))
            ax.set_xlim(-lim, lim)
            ax.set_ylim(0, dens.max() * 1.35)
        ax.legend(loc='upper left', frameon=False)
    axs[0].set_ylabel('probability density (1/mm)')
    fig.suptitle('Prediction error, closed-loop test cells (11,535 test cells x 8,401 days)', fontsize=11)
    name = 'hist_pred_error_test' + ('_logy' if logy else '')
    fig.savefig(OUT / f'{name}.png', bbox_inches='tight')
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight')
    plt.close(fig)
    print('->', OUT / f'{name}.png')


if __name__ == '__main__':
    redraw = 'plot' in sys.argv and HIST_CSV.exists() and ERR_CSV.exists()
    df = pd.read_csv(HIST_CSV) if redraw else run()
    plot(df, logy=False)
    plot(df, logy=True)
    de = pd.read_csv(ERR_CSV)
    plot_error(de, logy=False)
    plot_error(de, logy=True)

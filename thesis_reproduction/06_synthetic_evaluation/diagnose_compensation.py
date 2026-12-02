"""Direct diagnostic of output-channel compensation on the 11,535 test cells (final model, mm), and the source-order
sensitivity of the greedy error budget of recompute_attribution.py.

Definitions (per cell; all series centred references s_j and estimates est_j in mm, j = NTAL, NTOL, HYDL, noise):
    e_j = est_j - s_j                       error of output channel j (the noise channel is included only because the
                                            reconstruction identity needs it)
    L   = e_NTAL + e_NTOL + e_HYDL          summed error of the three loading channels
    r   = sum_j est_j - x = L + e_noise     reconstruction residual (x = sum_j s_j, the mixed synthetic observation)
Exact identity (pooled over cells and epochs, divided by cells x T -> mm^2):
    MSE(r) = sum_j MSE(e_j) + sum_{i<j} 2 <e_i, e_j>
The pairwise terms 2<e_i,e_j> quantify compensation (negative) or reinforcement (positive) without any projection or
source ordering. Computed for all periods (including the mean offset) and per period band of Table 4 (Parseval).

Per cell (all periods): MSE of each channel, MSE(L), MSE(r), the compensation ratio MSE(r) / (MSE(L) + MSE(e_noise)),
and corr(L, e_noise).

Order sensitivity: the greedy budget (target first, then the other sources) is recomputed for all 6 orders of the
other sources, and for 6 orders with the target projected LAST (correlated parts then count as the other sources).

Outputs: tables/tableL_compensation_pairs.csv, tables/tableL_compensation_cells.csv, tables/tableL_order_sensitivity.csv
"""
import sys, itertools
import numpy as np, pandas as pd, torch

sys.path.insert(0, r'G:\ESMGFZ\Closed-loop Results')
from plot_hist_pred_true import read_test_cells, RUN, CKPT
sys.path.insert(0, r'G:\Focus_Meeting')
from run_real_gnss_separation_2models import PatchFormer, ARCH

SRC = ['NTAL', 'NTOL', 'HYDL', 'Noise']
BANDS = [('> 400 d', 400, np.inf), ('120–400 d', 120, 400), ('30–120 d', 30, 120), ('7–30 d', 7, 30), ('< 7 d', 0, 7)]
TAB = RUN / 'tables'
split = pd.read_csv(TAB / 'cell_split.csv')
model = PatchFormer(4, **ARCH); model.load_state_dict(torch.load(CKPT, map_location='cpu', weights_only=False)); model.eval()


@torch.no_grad()
def infer(xn):
    return np.concatenate([model(torch.from_numpy(xn[b:b + 64])).numpy() for b in range(0, len(xn), 64)])


cs = split[split.split == 'test'].reset_index(drop=True)
li = np.rint(89.5 - cs.lat.values).astype(int); lj = np.rint(cs.lon.values + 179.5).astype(int)
tg = read_test_cells(li, lj)
n, _, T = tg.shape
freq = np.fft.rfftfreq(T, d=1.0); wgt = np.where(freq == 0, 1.0, 2.0)
period = np.where(freq > 0, 1 / np.maximum(freq, 1e-12), np.inf)
sels = [(period >= lo) & (period < hi) for _, lo, hi in BANDS] + [np.ones_like(freq, bool)]
bnames = [b[0] for b in BANDS] + ['all periods']
NB = len(sels)

PE = np.zeros((NB, 4, 4))                                  # pooled error Gram per band
orders = {}
for i in range(3):
    oth = [j for j in range(4) if j != i]
    orders[i] = [('target first', [i, *p]) for p in itertools.permutations(oth)] + \
                [('target last', [*p, i]) for p in itertools.permutations(oth)]
OS = {(b, i, k): np.zeros(5) for b in range(NB) for i in range(3) for k in range(12)}   # own, leak x3 (by source), unexpl
cells = []
I4 = np.eye(4)
for i0 in range(0, n, 256):
    g = tg[i0:i0 + 256].astype(np.float64)
    x = g.sum(1); sd = x.std(1, keepdims=True) + 1e-6
    xn = ((x - x.mean(1, keepdims=True)) / sd)[:, None].astype(np.float32)
    est = infer(xn).astype(np.float64) * sd[:, :, None] * 1e3
    ref = (g - g.mean(2, keepdims=True)) * 1e3
    assert np.allclose(ref.sum(1), (x - x.mean(1, keepdims=True)) * 1e3, atol=1e-6)   # references sum to x
    Fe, Fs = np.fft.rfft(est, axis=2), np.fft.rfft(ref, axis=2)
    Fd = Fe - Fs                                            # error spectra
    for b, sel in enumerate(sels):
        w = wgt[sel] / T
        Cdd = np.real(np.einsum('nif,njf,f->nij', Fd[..., sel], np.conj(Fd[..., sel]), w))
        PE[b] += Cdd.sum(0)
        Css = np.real(np.einsum('nif,njf,f->nij', Fs[..., sel], np.conj(Fs[..., sel]), w))
        Ces = np.real(np.einsum('nif,njf,f->nij', Fe[..., sel], np.conj(Fs[..., sel]), w))
        eps = 1e-12 * np.einsum('nii->n', Css)[:, None, None] * I4
        for i in range(3):
            E = Cdd[:, i, i]
            for k, (kind, o) in enumerate(orders[i]):
                L = np.linalg.cholesky(Css[:, o][:, :, o] + eps)
                c = np.linalg.solve(L, Ces[:, i, o][:, :, None])[:, :, 0]
                ti = o.index(i)
                ref_coef = np.zeros_like(c); ref_coef[:, :] = L[:, ti, :]       # s_i on the orthonormal basis
                d2 = (c - ref_coef) ** 2                                         # error energy along each basis vector
                acc = OS[(b, i, k)]
                acc[0] += d2[:, ti].sum()                                        # along the (orthogonalized) target
                for m, j in enumerate(o):
                    if j != i:
                        acc[1 + [s for s in range(4) if s != i].index(j)] += d2[:, m].sum()
                acc[4] += (E - d2.sum(1)).sum()
        if b == NB - 1:                                     # per-cell, all periods
            Lm = Cdd[:, :3, :3].sum((1, 2)); En = Cdd[:, 3, 3]; cLn = Cdd[:, :3, 3].sum(1)
            R = Cdd.sum((1, 2))
            for m in range(len(g)):
                cells.append(dict(lat=cs.lat[i0 + m], lon=cs.lon[i0 + m],
                                  mse_NTAL=Cdd[m, 0, 0] / T, mse_NTOL=Cdd[m, 1, 1] / T, mse_HYDL=Cdd[m, 2, 2] / T,
                                  mse_noise_channel=En[m] / T, mse_loading_sum=Lm[m] / T, mse_recon=R[m] / T,
                                  comp_ratio=R[m] / (Lm[m] + En[m]), corr_L_enoise=cLn[m] / np.sqrt(Lm[m] * En[m]),
                                  var_x=Css[m].sum() / T))
    print(f'[comp] {min(i0 + 256, n)}/{n}', flush=True)

norm = n * T
rows = []
for b, bn in enumerate(bnames):
    P = PE[b] / norm
    d = dict(band=bn, mse_recon=P.sum())
    for i in range(4):
        d[f'mse_{SRC[i]}'] = P[i, i]
    for i, j in itertools.combinations(range(4), 2):
        d[f'cross_{SRC[i]}_{SRC[j]}'] = 2 * P[i, j]
    Lm = P[:3, :3].sum(); En = P[3, 3]; cLn = P[:3, 3].sum()
    d.update(mse_loading_sum=Lm, cross_loading_noise=2 * cLn, corr_L_enoise=cLn / np.sqrt(Lm * En),
             compensated_pct=100 * (1 - P.sum() / np.trace(P)))
    rows.append(d)
pairs = pd.DataFrame(rows); pairs.to_csv(TAB / 'tableL_compensation_pairs.csv', index=False)
pd.DataFrame(cells).to_csv(TAB / 'tableL_compensation_cells.csv', index=False)

rows = []
for (b, i, k), a in OS.items():
    kind, o = orders[i][k]
    oth = [SRC[s] for s in range(4) if s != i]
    rows.append(dict(band=bnames[b], channel=SRC[i], kind=kind, order='-'.join(SRC[s] for s in o),
                     own=a[0] / norm, **{f'along_{s}': a[1 + m] / norm for m, s in enumerate(oth)}, unexplained=a[4] / norm))
osd = pd.DataFrame(rows); osd.to_csv(TAB / 'tableL_order_sensitivity.csv', index=False)

pd.set_option('display.width', 250)
print(pairs.round(4).to_string(index=False))
print(osd[osd.band == 'all periods'].round(4).to_string(index=False))

"""Source attribution of the separated loading components on the 11,535 test cells (final model, mm).

Adapts the BSS Eval decomposition (Vincent et al., 2006) to the four known sources of the mixed synthetic
observation (centred references s_j: NTAL, NTOL, HYDL, synthetic noise), separately in each period band of Table 4.

  Transfer matrix: per cell and band, est_i = sum_j G_ij s_j + a_i (least squares); G_ij is the gain of source j in
    output channel i, averaged over cells with weights equal to the energy of s_j. Column sums near 1 mean that the
    source is distributed over the channels without loss.
  Error budget (greedy orthogonal decomposition, Vincent et al. 2006, Sect. III): for loading channel i the target
    s_i is projected first, then the other sources in the order NTAL, NTOL, HYDL, noise, each orthogonalized against
    the previous ones, so
        ||est_i - s_i||^2 = own-signal amplitude error + sum_j leakage from source j + unexplained part
    holds exactly, with no cross terms. The part of a source that is correlated with the target is counted as target.
  Reconstruction residual r = sum_i est_i - x: in the same basis, each source contributes (its coefficient in the sum
    of the estimates minus its coefficient in x)^2 ("not assigned to any channel"), plus an unexplained part. Leakage
    between channels cancels in r.

Band values use band-specific gains and add up exactly to the all-periods values reported as 'sum of bands'
(one-sided rFFT Gram matrices, Parseval). Energies are pooled over cells and divided by (cells x T) -> mm^2.

Outputs: tables/tableK_transfer_matrix.csv, tables/tableK_error_budget.csv
"""
import sys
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
tg = read_test_cells(li, lj)                                         # (n, 4, T) metres
n, _, T = tg.shape
freq = np.fft.rfftfreq(T, d=1.0); wgt = np.where(freq == 0, 1.0, 2.0)
period = np.where(freq > 0, 1 / np.maximum(freq, 1e-12), np.inf)
masks = [(period >= lo) & (period < hi) for _, lo, hi in BANDS]
NB = len(BANDS) + 1                                                  # bands + broadband (index -1)

# accumulators over cells, per band: energies (mm^2 * T summed over cells)
acc = dict(Gnum=np.zeros((NB, 4, 4)), Gden=np.zeros((NB, 4)), err=np.zeros((NB, 3)), own=np.zeros((NB, 3)),
           leak=np.zeros((NB, 3, 4)), cross=np.zeros((NB, 3)), artif=np.zeros((NB, 3)), rec=np.zeros(NB),
           rec_src=np.zeros((NB, 4)), rec_cross=np.zeros(NB), rec_artif=np.zeros(NB), obs=np.zeros(NB),
           ref=np.zeros((NB, 4)))
I4 = np.eye(4)
for i0 in range(0, n, 256):
    g = tg[i0:i0 + 256].astype(np.float64)
    x = g.sum(1); sd = x.std(1, keepdims=True) + 1e-6
    xn = ((x - x.mean(1, keepdims=True)) / sd)[:, None].astype(np.float32)
    est = infer(xn).astype(np.float64) * sd[:, :, None] * 1e3       # (m, 4, T) mm
    ref = (g - g.mean(2, keepdims=True)) * 1e3
    Fe, Fs = np.fft.rfft(est, axis=2), np.fft.rfft(ref, axis=2)
    for b in range(NB):
        sel = masks[b] if b < len(BANDS) else np.ones_like(freq, bool)
        w = wgt[sel] / T
        Css = np.real(np.einsum('nif,njf,f->nij', Fs[..., sel], np.conj(Fs[..., sel]), w))
        Ces = np.real(np.einsum('nif,njf,f->nij', Fe[..., sel], np.conj(Fs[..., sel]), w))
        Cee = np.real(np.einsum('nif,njf,f->nij', Fe[..., sel], np.conj(Fe[..., sel]), w))
        G = Ces @ np.linalg.pinv(Css, hermitian=True)                # (m, 4, 4) per-cell gains
        sj = np.einsum('njj->nj', Css)                               # source energies
        acc['Gnum'][b] += (G * sj[:, None, :]).sum(0); acc['Gden'][b] += sj.sum(0)
        acc['ref'][b] += sj.sum(0)
        # greedy orthogonal decomposition (Vincent et al., 2006): target first, then the other sources in fixed order,
        # each made orthogonal to the previous ones (Cholesky of the reordered Gram), so all parts add up exactly
        E = np.einsum('nii->ni', Cee) - 2 * np.einsum('nii->ni', Ces) + sj   # ||e_i||^2
        eps = 1e-12 * np.einsum('nii->n', Css)[:, None, None] * I4
        for i in range(3):
            o = [i] + [j for j in range(4) if j != i]
            L = np.linalg.cholesky(Css[:, o][:, :, o] + eps)
            c = np.linalg.solve(L, Ces[:, i, o][:, :, None])[:, :, 0]   # coefficients on the orthonormal basis
            own = (c[:, 0] - L[:, 0, 0]) ** 2
            leak = c[:, 1:] ** 2
            acc['err'][b, i] += E[:, i].sum(); acc['own'][b, i] += own.sum()
            for k, j in enumerate(o[1:]):
                acc['leak'][b, i, j] += leak[:, k].sum()
            acc['artif'][b, i] += (E[:, i] - own - leak.sum(1)).sum()
        one = np.ones(4)
        R = np.einsum('i,nij,j->n', one, Cee, one) - 2 * np.einsum('i,nij,j->n', one, Ces, one) + np.einsum('i,nij,j->n', one, Css, one)
        L = np.linalg.cholesky(Css + eps)
        c = np.linalg.solve(L, Ces.sum(1)[:, :, None])[:, :, 0]      # sum of estimates on the basis of NTAL, NTOL, HYDL, noise
        d = L.sum(1)                                                 # the mixed synthetic observation on the same basis
        un = (c - d) ** 2
        acc['rec'][b] += R.sum(); acc['rec_src'][b] += un.sum(0); acc['rec_artif'][b] += (R - un.sum(1)).sum()
        acc['obs'][b] += np.einsum('i,nij,j->n', one, Css, one).sum()
    print(f'[attr] {min(i0 + 256, n)}/{n}', flush=True)

norm = n * T                       # Gram entries are sums over t; divide by cells x T -> mm^2 per sample
bnames = [b[0] for b in BANDS] + ['all periods']
rows = []
for b, bn in enumerate(bnames):
    Gm = acc['Gnum'][b] / acc['Gden'][b][None, :]
    for i, out in enumerate(SRC):
        for j, src in enumerate(SRC):
            rows.append(dict(band=bn, output=out, source=src, gain=Gm[i, j]))
pd.DataFrame(rows).to_csv(TAB / 'tableK_transfer_matrix.csv', index=False)

rows = []
for b, bn in enumerate(bnames):
    for i, c in enumerate(SRC[:3]):
        d = dict(band=bn, channel=c, error_var=acc['err'][b, i] / norm, own_amplitude=acc['own'][b, i] / norm,
                 unexplained=acc['artif'][b, i] / norm,
                 reference_var=acc['ref'][b, i] / norm)
        for j, s in enumerate(SRC):
            if j != i:
                d[f'leak_{s}'] = acc['leak'][b, i, j] / norm
        rows.append(d)
    d = dict(band=bn, channel='Reconstruction', error_var=acc['rec'][b] / norm,
             unexplained=acc['rec_artif'][b] / norm, reference_var=acc['obs'][b] / norm)
    for j, s in enumerate(SRC):
        d[f'unassigned_{s}'] = acc['rec_src'][b, j] / norm
    rows.append(d)
bud = pd.DataFrame(rows)
sob = bud[bud.band.isin([x[0] for x in BANDS])].groupby('channel', sort=False).sum(numeric_only=True).reset_index()
bud = pd.concat([bud, sob.assign(band='sum of bands')], ignore_index=True); bud.to_csv(TAB / 'tableK_error_budget.csv', index=False)
pd.set_option('display.width', 250)
print(pd.DataFrame([r for r in pd.read_csv(TAB / 'tableK_transfer_matrix.csv').query("band == 'all periods'").itertuples()])
      .pivot(index='output', columns='source', values='gain').round(3))
print(bud.round(4).to_string(index=False))

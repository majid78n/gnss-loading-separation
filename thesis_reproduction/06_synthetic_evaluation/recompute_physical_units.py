"""Recomputes, for the FINAL model, the closed-loop statistics of Results v10 in millimetres (physical units).

Estimates are converted to millimetres by multiplying the network outputs by sigma_k (Methods Sect. 3.3, Eq. 11),
and references are the centred reference series in millimetres; this equals the normalized reference times sigma_k.

  test split (11,535 cells):
    * pooled statistics in mm (check against tableB) and in the normalized domain (check against tableA)
    * pooled observation variance in mm and the pooled ratio of reference to observation variance
    * reconstruction residual (sum of the four estimates minus the centred observation) in mm
    * correlations between the component errors in mm
    * cell-summed spectra in mm^2 -> band shares, band relative RMSE, band RMSE (mm), band gain; coherence and gain
      in 60 logarithmic period bins (as tableI); periodograms for Fig. S2
    * MSE (mm^2) as a function of the day within the 32-day patch
    * positional-shift test on the 1,000 cells of tableF (rng seed 2), pooled in mm
  train and val splits: pooled statistics in mm.

Outputs: tables/tableJ_*.csv
"""
import sys
import numpy as np, pandas as pd, torch

sys.path.insert(0, r'G:\ESMGFZ\Closed-loop Results')
from plot_hist_pred_true import read_test_cells, RUN, CKPT
sys.path.insert(0, r'G:\Focus_Meeting')
from run_real_gnss_separation_2models import PatchFormer, ARCH

L4 = ['NTAL', 'NTOL', 'HYDL', 'Synthetic noise']
L3 = L4[:3]
OFFSETS = [0, 1, 3, 6, 12, 23]
TAB = RUN / 'tables'
split = pd.read_csv(TAB / 'cell_split.csv')
model = PatchFormer(4, **ARCH); model.load_state_dict(torch.load(CKPT, map_location='cpu', weights_only=False)); model.eval()


@torch.no_grad()
def infer(xn, offset=0):
    pe = model.pos.pe
    if offset:
        model.pos.pe = pe[:, offset:]
    out = np.concatenate([model(torch.from_numpy(xn[b:b + 64])).numpy() for b in range(0, len(xn), 64)])
    model.pos.pe = pe
    return out


class Pooled:
    # running sums for pooled statistics over cells and epochs
    def __init__(self, n):
        self.s = {k: np.zeros(n) for k in ('p', 't', 'pp', 'tt', 'pt', 'ee')}; self.N = 0

    def add(self, p, t):                          # p, t: (cells, comp, L)
        e = p - t
        for k, v in (('p', p), ('t', t), ('pp', p * p), ('tt', t * t), ('pt', p * t), ('ee', e * e)):
            self.s[k] += v.sum((0, 2))
        self.N += p.shape[0] * p.shape[2]

    def table(self, names):
        m = {k: v / self.N for k, v in self.s.items()}
        vp, vt = m['pp'] - m['p'] ** 2, m['tt'] - m['t'] ** 2
        rows = []
        for j, c in enumerate(names):
            rmse = np.sqrt(m['ee'][j])
            rows.append(dict(component=c, ref_std=np.sqrt(vt[j]), est_std=np.sqrt(vp[j]), RMSE=rmse,
                             relRMSE_pct=100 * rmse / np.sqrt(vt[j]),
                             pearson_r=(m['pt'][j] - m['p'][j] * m['t'][j]) / np.sqrt(vp[j] * vt[j]),
                             amp_ratio=np.sqrt(vp[j] / vt[j]), bias=m['p'][j] - m['t'][j], MSE=m['ee'][j]))
        return pd.DataFrame(rows)


def run_split(name):
    cs = split[split.split == name].reset_index()
    li = np.rint(89.5 - cs.lat.values).astype(int); lj = np.rint(cs.lon.values + 179.5).astype(int)
    tg = read_test_cells(li, lj)                                   # (n, 4, L) metres
    T = tg.shape[-1]; NF = T // 2 + 1
    mm, nm = Pooled(4), Pooled(4)
    rec = dict(ee_mm=0.0, e_mm=0.0, ee_n=0.0, N=0, xx_mm=0.0)
    E = dict(s=np.zeros(4), ss=np.zeros((4, 4)))
    PP, TT, EE = (np.zeros((3, NF)) for _ in range(3)); PT = np.zeros((3, NF), complex)
    ph = np.zeros((3, 32)); vr_cell = []
    for i in range(0, len(tg), 512):
        g = tg[i:i + 512]
        x = g.sum(1); sd = x.std(1, keepdims=True) + 1e-6
        xn = ((x - x.mean(1, keepdims=True)) / sd)[:, None].astype(np.float32)
        pn = infer(xn).astype(np.float64)                            # normalized estimates (n, 4, L)
        tc = (g - g.mean(2, keepdims=True)).astype(np.float64)        # centred references, metres
        sdd = sd.astype(np.float64)[:, :, None]
        p_mm, t_mm = pn * sdd * 1e3, tc * 1e3
        mm.add(p_mm, t_mm); nm.add(pn, tc / sdd)
        xc_mm = (x - x.mean(1, keepdims=True)).astype(np.float64) * 1e3
        r_mm = p_mm.sum(1) - xc_mm
        rec['ee_mm'] += (r_mm ** 2).sum(); rec['e_mm'] += r_mm.sum(); rec['N'] += r_mm.size
        rec['ee_n'] += ((pn.sum(1) - xn[:, 0]) ** 2).sum(); rec['xx_mm'] += (xc_mm ** 2).sum()
        vr_cell.append((t_mm[:, :3].var(2) / xc_mm.var(1, keepdims=True)))
        if name == 'test':
            e = p_mm - t_mm
            E['s'] += e.sum((0, 2)); E['ss'] += np.einsum('nit,njt->ij', e, e)
            p3, t3, e3 = p_mm[:, :3], t_mm[:, :3], e[:, :3]
            Fp, Ft, Fe = np.fft.rfft(p3, axis=2), np.fft.rfft(t3, axis=2), np.fft.rfft(e3, axis=2)
            PP += (np.abs(Fp) ** 2).sum(0); TT += (np.abs(Ft) ** 2).sum(0); EE += (np.abs(Fe) ** 2).sum(0)
            PT += (Fp * np.conj(Ft)).sum(0)
            ph += (e3 ** 2)[:, :, :T // 32 * 32].reshape(e3.shape[0], 3, -1, 32).sum((0, 2))
        print(f'[{name}] {min(i + 512, len(tg))}/{len(tg)}', flush=True)

    out = mm.table(L4).assign(split=name, domain='mm')
    out = pd.concat([out, nm.table(L4).assign(split=name, domain='normalized')])
    N = rec['N']
    out = pd.concat([out, pd.DataFrame([dict(component='Reconstruction', RMSE=np.sqrt(rec['ee_mm'] / N), MSE=rec['ee_mm'] / N,
                                             bias=rec['e_mm'] / N, ref_std=np.sqrt(rec['xx_mm'] / N), split=name, domain='mm'),
                                        dict(component='Reconstruction', RMSE=np.sqrt(rec['ee_n'] / N), MSE=rec['ee_n'] / N,
                                             split=name, domain='normalized')])])
    vr = np.concatenate(vr_cell)
    out = pd.concat([out, pd.DataFrame([dict(component=c, split=name, domain='mm', var_ratio_pooled=(out.query(
        "domain=='mm' and component==@c").ref_std.iloc[0] / np.sqrt(rec['xx_mm'] / N)) ** 2, var_ratio_cell_median=np.median(vr[:, j]))
        for j, c in enumerate(L3)])])
    out.to_csv(TAB / f'tableJ_pooled_{name}.csv', index=False)
    print(out.round(4).to_string(index=False), flush=True)
    if name != 'test':
        return

    # error correlations (mm)
    m = E['s'] / N; C = E['ss'] / N - np.outer(m, m); d = np.sqrt(np.diag(C))
    pd.DataFrame(C / np.outer(d, d), index=L4, columns=L4).to_csv(TAB / 'tableJ_error_correlation_mm.csv')
    print(pd.DataFrame(C / np.outer(d, d), index=L4, columns=L4).round(3), flush=True)

    # spectra (mm^2): Parseval with the one-sided weights; band RMSE = sqrt(error variance in band) over all cells
    freq = np.fft.rfftfreq(T, d=1.0); wgt = np.where(freq == 0, 1.0, 2.0)
    period = np.where(freq > 0, 1 / np.maximum(freq, 1e-12), np.inf)
    ncell = len(tg)
    BANDS = [('> 400 d', 400, np.inf), ('120–400 d', 120, 400), ('30–120 d', 30, 120), ('7–30 d', 7, 30), ('< 7 d', 0, 7)]
    rows = []
    for j, c in enumerate(L3):
        te, tt = (wgt * EE[j]).sum(), (wgt * TT[j]).sum()
        for bn, lo, hi in BANDS:
            b = (period >= lo) & (period < hi)
            rows.append(dict(component=c, band=bn, share_of_error_var=(wgt * EE[j])[b].sum() / te,
                             share_of_ref_var=(wgt * TT[j])[b].sum() / tt,
                             band_relRMSE_pct=100 * np.sqrt((wgt * EE[j])[b].sum() / (wgt * TT[j])[b].sum()),
                             band_RMSE_mm=np.sqrt((wgt * EE[j])[b].sum() / (ncell * T * T)),
                             band_ref_std_mm=np.sqrt((wgt * TT[j])[b].sum() / (ncell * T * T)),
                             band_gain=np.real((wgt[b] * PT[j][b]).sum()) / (wgt[b] * TT[j][b]).sum()))
    pd.DataFrame(rows).to_csv(TAB / 'tableJ_bands_mm.csv', index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False), flush=True)
    pd.DataFrame({'freq_cpd': freq, **{f'ref_{c}': TT[j] / (ncell * T) for j, c in enumerate(L3)},
                  **{f'est_{c}': PP[j] / (ncell * T) for j, c in enumerate(L3)},
                  **{f'err_{c}': EE[j] / (ncell * T) for j, c in enumerate(L3)}}).to_csv(TAB / 'tableJ_periodograms_mm.csv', index=False)

    edges = np.logspace(np.log10(2), np.log10(T), 61); thr = []
    for j, c in enumerate(L3):
        rr = []
        for a, b in zip(edges[:-1], edges[1:]):
            msk = (period >= a) & (period < b)
            if msk.any():
                pt, pp, tt = PT[j][msk].sum(), PP[j][msk].sum(), TT[j][msk].sum()
                rr.append((np.sqrt(a * b), abs(pt) ** 2 / (pp * tt), abs(pt) / tt))
        pr, coh, gain = map(np.array, zip(*rr))
        thr.append(dict(component=c, longest_period_coh_below_0p5_d=pr[coh < 0.5].max() if (coh < 0.5).any() else np.nan,
                        coh_above_0p8_for_periods_longer_than_d=pr[coh <= 0.8].max() if (coh <= 0.8).any() else np.nan,
                        min_coh_above_30d=coh[pr > 30].min()))
        pd.DataFrame({'period_d': pr, 'coherence': coh, 'gain': gain}).to_csv(TAB / f'tableJ_coherence_mm_{c}.csv', index=False)
    pd.DataFrame(thr).to_csv(TAB / 'tableJ_spectral_thresholds_mm.csv', index=False)
    print(pd.DataFrame(thr).round(2).to_string(index=False), flush=True)

    mse = ph / (ncell * (T // 32)); ratio = mse / mse.mean(1, keepdims=True)
    interior = mse[:, 2:30].mean(1, keepdims=True); excess = np.clip(mse - interior, 0, None).sum(1) / mse.sum(1)
    pd.DataFrame({'day_in_patch': np.arange(32), **{c: ratio[j] for j, c in enumerate(L3)},
                  **{f'mse_mm2_{c}': mse[j] for j, c in enumerate(L3)}}).to_csv(TAB / 'tableJ_patch_position_mm.csv', index=False)
    for j, c in enumerate(L3):
        print(f'[patch mm] {c}: first {100 * (ratio[j, 0] - 1):+.1f}%, last {100 * (ratio[j, -1] - 1):+.1f}%, '
              f'excess {100 * excess[j]:.2f}% of the MSE', flush=True)

    # positional-shift test, same 1,000 cells as tableF, pooled in mm
    test_ids = np.where(split.split.values == 'test')[0]
    sc = np.random.default_rng(0 + 2).choice(test_ids, 1000, replace=False)
    pos = np.searchsorted(test_ids, sc)
    g = tg[pos]; x = g.sum(1); sd = x.std(1, keepdims=True) + 1e-6
    xn = ((x - x.mean(1, keepdims=True)) / sd)[:, None].astype(np.float32)
    t_mm = (g - g.mean(2, keepdims=True)).astype(np.float64) * 1e3
    sh = []
    for k in OFFSETS:
        pn = infer(xn, offset=k).astype(np.float64)
        a, b = Pooled(4), Pooled(4)
        a.add(pn * sd.astype(np.float64)[:, :, None] * 1e3, t_mm); b.add(pn, t_mm / (sd.astype(np.float64)[:, :, None] * 1e3))
        sh.append(a.table(L4).assign(pe_offset_patches=k, domain='mm'))
        sh.append(b.table(L4).assign(pe_offset_patches=k, domain='normalized'))
        print(f'[shift] k={k}', flush=True)
    sh = pd.concat(sh); sh.to_csv(TAB / 'tableJ_positional_shift_mm.csv', index=False)
    print(sh[sh.component.isin(L3)][['pe_offset_patches', 'domain', 'component', 'pearson_r', 'amp_ratio', 'RMSE', 'relRMSE_pct']]
          .round(3).to_string(index=False), flush=True)


if __name__ == '__main__':
    for s in (sys.argv[1:] or ['test', 'val', 'train']):
        run_split(s)

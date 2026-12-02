"""Recomputes, for the FINAL model and all 11,535 test cells (normalized domain), the spectral and patch-position
diagnostics of Text S1.3-S1.4, which exist on disk only as figures:
  * cell-summed auto- and cross-spectra -> band shares and band relative RMSE (check against tableE),
    coherence and gain in logarithmic period bins (as in Fig. S2) -> threshold periods;
  * MSE as a function of the day within the 32-day patch (counted from the start of the series).
Output: tables/tableI_spectral_thresholds.csv, tables/tableI_bands_recomputed.csv, tables/tableI_patch_position.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch

sys.path.insert(0, r'G:\ESMGFZ\Closed-loop Results')
from plot_hist_pred_true import read_test_cells, RUN, CKPT
sys.path.insert(0, r'G:\Focus_Meeting')
from run_real_gnss_separation_2models import PatchFormer, ARCH

L3 = ['NTAL', 'NTOL', 'HYDL']
split = pd.read_csv(RUN / 'tables' / 'cell_split.csv')
test = split[split.split == 'test'].reset_index(drop=True)
li = np.rint(89.5 - test.lat.values).astype(int); lj = np.rint(test.lon.values + 179.5).astype(int)
tg = read_test_cells(li, lj)
model = PatchFormer(4, **ARCH); model.load_state_dict(torch.load(CKPT, map_location='cpu', weights_only=False)); model.eval()

T = tg.shape[-1]; NF = T // 2 + 1
PP, TT, EE = (np.zeros((3, NF)) for _ in range(3)); PT = np.zeros((3, NF), complex)
ph_e2 = np.zeros((3, 32))
with torch.no_grad():
    for i in range(0, len(tg), 512):
        g = tg[i:i + 512]
        x = g.sum(1); sd = x.std(1, keepdims=True) + 1e-6
        xn = ((x - x.mean(1, keepdims=True)) / sd)[:, None].astype(np.float32)
        pn = np.concatenate([model(torch.from_numpy(xn[b:b + 64])).numpy() for b in range(0, len(xn), 64)])[:, :3]
        tn = (g[:, :3] - g[:, :3].mean(2, keepdims=True)) / sd[:, None]
        p, t = pn.astype(np.float64), tn.astype(np.float64); e = p - t
        Fp, Ft, Fe = np.fft.rfft(p, axis=2), np.fft.rfft(t, axis=2), np.fft.rfft(e, axis=2)
        PP += (np.abs(Fp) ** 2).sum(0); TT += (np.abs(Ft) ** 2).sum(0); EE += (np.abs(Fe) ** 2).sum(0)
        PT += (Fp * np.conj(Ft)).sum(0)
        ph_e2 += (e ** 2).reshape(e.shape[0], 3, -1)[:, :, :T // 32 * 32].reshape(e.shape[0], 3, -1, 32).sum((0, 2))
        print(f'[cells] {min(i + 512, len(tg))}/{len(tg)}', flush=True)

freq = np.fft.rfftfreq(T, d=1.0)
wgt = np.where(freq == 0, 1.0, 2.0)
period = np.where(freq > 0, 1 / np.maximum(freq, 1e-12), np.inf)
BANDS = [('> 400 d', 400, np.inf), ('120–400 d', 120, 400), ('30–120 d', 30, 120), ('7–30 d', 7, 30), ('< 7 d', 0, 7)]
rows = []
for j, c in enumerate(L3):
    te, tt = (wgt * EE[j]).sum(), (wgt * TT[j]).sum()
    for name, lo, hi in BANDS:
        b = (period >= lo) & (period < hi)
        rows.append(dict(component=c, band=name, share_of_error_var=(wgt * EE[j])[b].sum() / te,
                         share_of_ref_var=(wgt * TT[j])[b].sum() / tt,
                         band_relRMSE_pct=100 * np.sqrt((wgt * EE[j])[b].sum() / (wgt * TT[j])[b].sum()),
                         band_gain=np.real((wgt[b] * PT[j][b]).sum()) / (wgt[b] * TT[j][b]).sum()))
bands = pd.DataFrame(rows); bands.to_csv(RUN / 'tables' / 'tableI_bands_recomputed.csv', index=False)
E = pd.read_csv(RUN / 'tables' / 'tableE_error_by_period_band_test.csv', encoding_errors='replace')
E = E[E.component.isin(L3)].reset_index(drop=True)
print('[check] max |share_of_error_var - tableE|', np.abs(bands.share_of_error_var - E.share_of_error_var).max(),
      ' max |band_relRMSE - tableE|', np.abs(bands.band_relRMSE_pct - E.band_relRMSE_pct).max())

# coherence and gain in 60 logarithmic period bins between 2 and 8,401 days (spectra summed within bins)
edges = np.logspace(np.log10(2), np.log10(T), 61)
thr = []
for j, c in enumerate(L3):
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (period >= a) & (period < b)
        if not m.any():
            continue
        pt, pp, tt = PT[j][m].sum(), PP[j][m].sum(), TT[j][m].sum()
        rows.append((np.sqrt(a * b), abs(pt) ** 2 / (pp * tt), abs(pt) / tt))
    pr, coh, gain = map(np.array, zip(*rows))
    below05 = pr[coh < 0.5].max() if (coh < 0.5).any() else np.nan      # longest period with coherence < 0.5
    above08 = pr[coh <= 0.8].max() if (coh <= 0.8).any() else np.nan    # coherence > 0.8 at all longer periods
    thr.append(dict(component=c, longest_period_coh_below_0p5_d=below05, coh_above_0p8_for_periods_longer_than_d=above08,
                    min_coh_above_30d=coh[pr > 30].min()))
    pd.DataFrame({'period_d': pr, 'coherence': coh, 'gain': gain}).to_csv(RUN / 'tables' / f'tableI_coherence_{c}.csv', index=False)
pd.DataFrame(thr).to_csv(RUN / 'tables' / 'tableI_spectral_thresholds.csv', index=False)
print(pd.DataFrame(thr).round(2).to_string(index=False))

# patch position
n_cells = len(tg)
mse_phase = ph_e2 / (n_cells * (T // 32))
ratio = mse_phase / mse_phase.mean(1, keepdims=True)
interior = mse_phase[:, 2:30].mean(1, keepdims=True)
excess = (np.clip(mse_phase - interior, 0, None)).sum(1) / mse_phase.sum(1)
pp_ = pd.DataFrame({'day_in_patch': np.arange(32), **{c: ratio[j] for j, c in enumerate(L3)}})
pp_.to_csv(RUN / 'tables' / 'tableI_patch_position.csv', index=False)
for j, c in enumerate(L3):
    print(f'[patch] {c}: first day {100 * (ratio[j, 0] - 1):+.1f}%, last day {100 * (ratio[j, -1] - 1):+.1f}% '
          f'relative to the patch mean; excess over the interior mean = {100 * excess[j]:.2f}% of the MSE')

"""Independent time-domain verification of the reconstruction-compensation results (diagnose_compensation.py used
rFFT Gram matrices; this script sums products of the error series directly over epochs).

Test cells of tables/cell_split.csv, final checkpoint, mm. Per cell c and epoch t:
    s_j      centred reference of source j (NTAL, NTOL, HYDL, noise); the centred mixed synthetic observation is
             x = sum_j s_j (checked)
    est_j    network output j times sigma_c (Methods Eq. 11), NOT re-centred (its mean offset is part of the error)
    e_j      = est_j - s_j
    L        = e_NTAL + e_NTOL + e_HYDL
    r        = sum_j est_j - x = sum_j e_j
Pooled MSE and cross terms: sums over all cells and epochs divided by (cells x epochs); cross term 2<e_i,e_j> with
<a,b> = sum a*b / (cells x epochs), raw (uncentred) products, so the identity
    MSE(r) = sum_j MSE(e_j) + sum_{i<j} 2<e_i,e_j>
holds exactly. Mean-offset part of each term: sum_c T m_i m_j / (cells x T), m = per-cell mean of the error.
Correlations between L and e_noise are reported four ways (pooled/per-cell x uncentred/centred).

Outputs: tables/tableM_verified_pooled.csv, tables/tableM_verified_cells.csv
"""
import sys
import numpy as np, pandas as pd, torch

sys.path.insert(0, r'G:\ESMGFZ\Closed-loop Results')
from plot_hist_pred_true import read_test_cells, RUN, CKPT
sys.path.insert(0, r'G:\Focus_Meeting')
from run_real_gnss_separation_2models import PatchFormer, ARCH

SRC = ['NTAL', 'NTOL', 'HYDL', 'Noise']
TAB = RUN / 'tables'
split = pd.read_csv(TAB / 'cell_split.csv')
model = PatchFormer(4, **ARCH); model.load_state_dict(torch.load(CKPT, map_location='cpu', weights_only=False)); model.eval()

cs = split[split.split == 'test'].reset_index(drop=True)
li = np.rint(89.5 - cs.lat.values).astype(int); lj = np.rint(cs.lon.values + 179.5).astype(int)
tg = read_test_cells(li, lj)
n, _, T = tg.shape
assert np.isfinite(tg).all()

S = np.zeros((4, 4)); M = np.zeros((4, 4))          # raw products; mean-offset products
SLn = np.zeros(3)                                    # sum L^2, sum e_n^2, sum L e_n
Lsum = 0.0; Nsum = 0.0                               # sums for pooled centring
max_x_err = 0.0
cells = []
with torch.no_grad():
    for i0 in range(0, n, 256):
        g = tg[i0:i0 + 256].astype(np.float64)
        x = g.sum(1); sd = x.std(1, keepdims=True) + 1e-6
        xn = ((x - x.mean(1, keepdims=True)) / sd)[:, None].astype(np.float32)
        out = np.concatenate([model(torch.from_numpy(xn[b:b + 64])).numpy() for b in range(0, len(xn), 64)])
        est = out.astype(np.float64) * sd[:, :, None] * 1e3
        ref = (g - g.mean(2, keepdims=True)) * 1e3
        xc = (x - x.mean(1, keepdims=True)) * 1e3
        max_x_err = max(max_x_err, np.abs(ref.sum(1) - xc).max())
        e = est - ref                                                    # (m, 4, T)
        r = est.sum(1) - xc
        assert np.allclose(r, e.sum(1), atol=1e-9)
        S += np.einsum('nit,njt->ij', e, e)
        m = e.mean(2); M += T * np.einsum('ni,nj->ij', m, m)
        L = e[:, :3].sum(1); En = e[:, 3]
        SLn += [(L ** 2).sum(), (En ** 2).sum(), (L * En).sum()]
        Lsum += L.sum(); Nsum += En.sum()
        mse = (e ** 2).mean(2); mL = (L ** 2).mean(1); mr = (r ** 2).mean(1)
        Lc = L - L.mean(1, keepdims=True); Ec = En - En.mean(1, keepdims=True)
        for k in range(len(g)):
            cells.append(dict(lat=cs.lat[i0 + k], lon=cs.lon[i0 + k],
                              **{f'mse_{SRC[j]}': mse[k, j] for j in range(4)},
                              mse_L=mL[k], mse_recon=mr[k], ratio_recon_to_L=mr[k] / mL[k],
                              corr_L_noise_uncentred=(L[k] * En[k]).sum() / np.sqrt((L[k] ** 2).sum() * (En[k] ** 2).sum()),
                              corr_L_noise_centred=(Lc[k] * Ec[k]).sum() / np.sqrt((Lc[k] ** 2).sum() * (Ec[k] ** 2).sum())))
        print(f'[verify] {min(i0 + 256, n)}/{n}', flush=True)

N = n * T
P = S / N; Pm = M / N
rows = [dict(quantity='n_cells', value=n), dict(quantity='n_epochs', value=T),
        dict(quantity='max_abs_ref_sum_minus_x_mm', value=max_x_err)]
for j in range(4):
    rows.append(dict(quantity=f'mse_{SRC[j]}', value=P[j, j], mean_offset_part=Pm[j, j]))
for i in range(4):
    for j in range(i + 1, 4):
        rows.append(dict(quantity=f'cross_{SRC[i]}_{SRC[j]}', value=2 * P[i, j], mean_offset_part=2 * Pm[i, j]))
sum_mse = np.trace(P); sum_cross = P.sum() - np.trace(P)
rows += [dict(quantity='sum_channel_mse', value=sum_mse), dict(quantity='sum_cross_terms', value=sum_cross),
         dict(quantity='mse_recon_from_identity', value=sum_mse + sum_cross),
         dict(quantity='cross_noise_pairs', value=2 * P[:3, 3].sum()),
         dict(quantity='cross_loading_pairs', value=2 * (P[0, 1] + P[0, 2] + P[1, 2])),
         dict(quantity='mse_L', value=P[:3, :3].sum())]
c = pd.DataFrame(cells)
rows.append(dict(quantity='mse_recon_direct', value=(c.mse_recon * T).sum() / N))
lL, lN, lLN = SLn / N
mL_, mN_ = Lsum / N, Nsum / N
rows += [dict(quantity='corr_L_noise_pooled_uncentred', value=lLN / np.sqrt(lL * lN)),
         dict(quantity='corr_L_noise_pooled_centred', value=(lLN - mL_ * mN_) / np.sqrt((lL - mL_ ** 2) * (lN - mN_ ** 2))),
         dict(quantity='corr_L_noise_cell_median_uncentred', value=c.corr_L_noise_uncentred.median()),
         dict(quantity='corr_L_noise_cell_median_centred', value=c.corr_L_noise_centred.median()),
         dict(quantity='corr_L_noise_cell_p05_centred', value=c.corr_L_noise_centred.quantile(0.05)),
         dict(quantity='corr_L_noise_cell_p95_centred', value=c.corr_L_noise_centred.quantile(0.95))]
R = c.ratio_recon_to_L
rows += [dict(quantity='ratio_min_denominator_mse_L', value=c.mse_L.min()),
         dict(quantity='ratio_n_nonfinite', value=int((~np.isfinite(R)).sum())),
         dict(quantity='ratio_median', value=R.median()), dict(quantity='ratio_p05', value=R.quantile(0.05)),
         dict(quantity='ratio_p95', value=R.quantile(0.95)), dict(quantity='ratio_max', value=R.max()),
         dict(quantity='frac_ratio_lt_1', value=(R < 1).mean()), dict(quantity='frac_ratio_lt_0.1', value=(R < 0.1).mean()),
         dict(quantity='frac_ratio_lt_0.01', value=(R < 0.01).mean())]
pd.DataFrame(rows).to_csv(TAB / 'tableM_verified_pooled.csv', index=False)
c.to_csv(TAB / 'tableM_verified_cells.csv', index=False)
pd.set_option('display.width', 200)
print(pd.DataFrame(rows).to_string(index=False))

"""Calendar-position and gap diagnostics for the FINAL closed-loop model, on the 1,000 test cells of the
positional-shift test of gnss_1d_patchformer_closed_loop_final.ipynb (rng seed 2), all in the normalized domain.

  A  network, positional encoding unshifted (k = 0) and shifted by one patch (k = 1)  -> must reproduce tableF
  B  date-only baseline: on each date, the mean normalized reference of the 8,000 training cells (no input used)
  C  same-date lookup: the mean normalized reference of the K = 5 training cells whose normalized input series
     correlates best with the test input over the full record (same dates; no learning)
  D  C with the training library shifted by 365 days (calendar broken; circular shift)
  E  gaps: each test cell receives the observation mask of a randomly drawn GNSS station and is normalized and
     zero-filled as in Methods Sect. 3.5.2; estimates are compared with the known references on the observed
     epochs (both centred over those epochs), alongside the gap-free estimates on the same epochs.

Outputs: tables/tableG_calendar_baselines.csv, tables/tableH_gap_effect.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import netCDF4, torch

sys.path.insert(0, r'G:\Focus_Meeting')
from run_real_gnss_separation_2models import PatchFormer, ARCH

RUN = Path(r'G:/ESMGFZ/Closed-loop Results/patchformer_land_4src_direct_noise_8k2k')
CKPT = RUN / 'best_patchformer_land_4src_direct_noise_8k2k.pt'
FILES = [Path(r'G:/ESMGFZ/UNET/NTAL_1deg.nc'), Path(r'G:/ESMGFZ/UNET/NTOL_1deg.nc'), Path(r'G:/ESMGFZ/UNET/HYDL_1deg.nc'),
         Path(r'G:/ESMGFZ/DAILY_VERTICAL_1deg/Noise_1deg_Hector_direct_rechunked.nc')]
NPZ = Path(r'G:/Focus_Meeting/patchformer_dataset.npz')
LOAD = ['NTAL', 'NTOL', 'HYDL']
K_NN, SHIFT_DAYS, BATCH = 5, 365, 64

# ---- cells: candidate order of the notebook (= rows of cell_split.csv); shift-test cells as in the notebook
split = pd.read_csv(RUN / 'tables' / 'cell_split.csv')
test_ids = np.where(split.split.values == 'test')[0]
train_ids = np.where(split.split.values == 'train')[0]
sc = np.random.default_rng(0 + 2).choice(test_ids, 1000, replace=False)
cells = np.concatenate([train_ids, sc])
li = np.rint(89.5 - split.lat.values[cells]).astype(int); lj = np.rint(split.lon.values[cells] + 179.5).astype(int)
n_tr = len(train_ids)

# ---- read: x (metres, float32, summed in the notebook's order) and the loadings (mm, float16)
x, Y = None, None
for j, f in enumerate(FILES):
    ds = netCDF4.Dataset(f)
    v = ds['up'] if 'up' in ds.variables else ds['noise']
    scale = 1e-3 if getattr(v, 'units', 'm') == 'mm' else 1.0
    L = v.shape[0]
    if x is None:
        x = np.zeros((len(cells), L), np.float32); Y = np.empty((3, len(cells), L), np.float16)
    for t0 in range(0, L, 512):
        blk = (np.ma.filled(v[t0:t0 + 512], np.nan).astype(np.float32)[:, li, lj].T * np.float32(scale))
        x[:, t0:t0 + blk.shape[1]] += blk
        if j < 3:
            Y[j, :, t0:t0 + blk.shape[1]] = blk * 1e3
    ds.close(); print('[data] read', f.name, flush=True)
assert np.isfinite(x).all()

# ---- normalization (Eqs. 11-12, float32 as in the notebook)
mu = x.mean(1, keepdims=True); sd = x.std(1, keepdims=True) + np.float32(1e-6)
xn = ((x - mu) / sd).astype(np.float32)
TN = np.empty((3, len(cells), L), np.float16)
for j in range(3):
    y = Y[j].astype(np.float32) * np.float32(1e-3)
    TN[j] = (y - y.mean(1, keepdims=True)) / sd
del Y
xs, ts = xn[n_tr:], TN[:, n_tr:].astype(np.float32)          # test cells (1000)


def pooled(p, t):
    # pooled r, relative RMSE (%), amplitude ratio over cells and epochs; p, t: (3, n, L) normalized
    out = {}
    for j, c in enumerate(LOAD):
        a, b = p[j].astype(np.float64).ravel(), t[j].astype(np.float64).ravel()
        a0, b0 = a - a.mean(), b - b.mean()
        out[c] = dict(r=(a0 @ b0) / np.sqrt((a0 @ a0) * (b0 @ b0)), rel_rmse=100 * np.sqrt(((a - b) ** 2).mean()) / b.std(),
                      amp_ratio=a.std() / b.std())
    return out


model = PatchFormer(4, **ARCH)
model.load_state_dict(torch.load(CKPT, map_location='cpu', weights_only=False)); model.eval()


@torch.no_grad()
def infer(inp, offset=0):
    pe = model.pos.pe
    if offset:
        model.pos.pe = pe[:, offset:]
    out = np.concatenate([model(torch.from_numpy(inp[b:b + BATCH, None])).numpy() for b in range(0, len(inp), BATCH)])
    model.pos.pe = pe
    return out                                                  # (n, 4, L)


rows = []
def add(name, info, res):
    for c, m in res.items():
        rows.append(dict(method=name, information=info, component=c, **m))
    print(f'[{name}]', {c: round(m["r"], 3) for c, m in res.items()}, flush=True)


p0 = infer(xs)
add('PatchFormer (k=0)', 'input + position', pooled(p0[:, :3].transpose(1, 0, 2), ts))
p1 = infer(xs, offset=1)
add('PatchFormer, PE shifted 1 patch', 'input + wrong position', pooled(p1[:, :3].transpose(1, 0, 2), ts)); del p1

ttr = TN[:, :n_tr]
clim = np.stack([ttr[j].astype(np.float32).mean(0) for j in range(3)])                 # (3, L)
add('Date-only mean of training cells', 'date only', pooled(np.broadcast_to(clim[:, None], ts.shape), ts))


def lookup(lib_x, lib_t):
    C = xs @ lib_x.T / L                                       # ~ Pearson r (unit-variance, zero-mean series)
    nn = np.argsort(-C, axis=1)[:, :K_NN]
    pred = np.stack([np.stack([lib_t[j][nn[i]].astype(np.float32).mean(0) for i in range(len(xs))]) for j in range(3)])
    return pred, nn, np.take_along_axis(C, nn[:, :1], 1)[:, 0]


pl, nn, cbest = lookup(xn[:n_tr], ttr)
add(f'Same-date lookup (K={K_NN})', 'input + date (training library)', pooled(pl, ts))
lat_c, lon_c = np.radians(split.lat.values[cells]), np.radians(split.lon.values[cells])
i_t, i_n = np.arange(n_tr, len(cells)), nn[:, 0]
dkm = 6371 * np.arccos(np.clip(np.sin(lat_c[i_t]) * np.sin(lat_c[i_n]) +
                              np.cos(lat_c[i_t]) * np.cos(lat_c[i_n]) * np.cos(lon_c[i_t] - lon_c[i_n]), -1, 1))
print(f'[lookup] best match: median input correlation {np.median(cbest):.3f}, median distance {np.median(dkm):.0f} km, '
      f'{100 * np.mean(dkm < 200):.0f}% within 200 km', flush=True)
del pl
psh, _, cb2 = lookup(np.roll(xn[:n_tr], SHIFT_DAYS, axis=1), np.roll(ttr, SHIFT_DAYS, axis=2))
add(f'Lookup, library shifted {SHIFT_DAYS} d', 'input + wrong date', pooled(psh, ts)); del psh
tab = pd.DataFrame(rows)
tab.attrs = {}
tab.to_csv(RUN / 'tables' / 'tableG_calendar_baselines.csv', index=False)
pd.DataFrame({'lat': split.lat.values[sc], 'lon': split.lon.values[sc], 'nn_dist_km': dkm, 'nn_input_r': cbest}).to_csv(
    RUN / 'tables' / 'tableG_lookup_neighbours.csv', index=False)

# ---- E: gaps from real stations (Methods 3.5.2 treatment), evaluated on observed epochs
mask_all = np.load(NPZ)['mask']
st = np.random.default_rng(3).choice(len(mask_all), len(xs), replace=True)
M = mask_all[st]
cover = M.mean(1)
xr = x[n_tr:].astype(np.float64)
nobs = M.sum(1, keepdims=True)
mo = (xr * M).sum(1, keepdims=True) / nobs
so = np.sqrt((((xr - mo) * M) ** 2).sum(1, keepdims=True) / nobs)
xg = np.where(M, (xr - mo) / so, 0.0).astype(np.float32)
pg = infer(xg)[:, :3] * so[:, None] * 1e3                      # mm
pf = p0[:, :3] * sd[n_tr:, None].astype(np.float64) * 1e3      # gap-free estimates, mm
tm = ts.transpose(1, 0, 2) * sd[n_tr:, None].astype(np.float64) * 1e3   # references, mm


def per_cell(p, t):
    r, rel = np.empty((len(p), 3)), np.empty((len(p), 3))
    for i in range(len(p)):
        m = M[i]
        a = p[i][:, m]; b = t[i][:, m]
        a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
        r[i] = (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))
        rel[i] = np.sqrt(((a - b) ** 2).mean(1)) / b.std(1)
    return r, rel


rg, eg = per_cell(pg, tm); rf, ef = per_cell(pf, tm)
gr = []
for lab, sel in (('all', np.ones(len(xs), bool)), ('coverage < 40%', cover < 0.4), ('40-70%', (cover >= 0.4) & (cover < 0.7)),
                 ('>= 70%', cover >= 0.7)):
    for j, c in enumerate(LOAD):
        gr.append(dict(subset=lab, n=int(sel.sum()), component=c, median_r_gapfree=np.median(rf[sel, j]),
                       median_r_gapped=np.median(rg[sel, j]), median_relrmse_gapfree=np.median(ef[sel, j]),
                       median_relrmse_gapped=np.median(eg[sel, j])))
gt = pd.DataFrame(gr)
gt.to_csv(RUN / 'tables' / 'tableH_gap_effect.csv', index=False)
print(f'[gaps] median coverage of the assigned station masks {np.median(cover):.2f}')
print(gt.round(3).to_string(index=False))
print(tab.round(3).to_string(index=False))

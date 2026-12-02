"""Start-date (re-origin) test for the FINAL closed-loop PatchFormer -- no retraining, checkpoint unchanged.

Same 1,000 test cells as the positional-shift test (tableF; rng seed 0 + 2 on the test ids of cell_split.csv).
For each start offset t0 (days), only the epochs t0 ... 8400 are used, so input and references stay physically
matched (no seasonal transplant). Two placements of the same truncated record are compared:

  aligned    : the record stays on its true calendar position; epochs before t0 are unobserved and filled with
               zero after centring, exactly as for real GNSS stations (Methods Sect. 3.5.2); positional
               encoding index 0 = 1 January 2000.
  re-origin  : the same record is moved to index 0, i.e. the network is told the record starts on 1 January 2000
               although it starts t0 days later; the remaining t0 positions at the end are filled with zero.

Normalization (Eq. 10) uses the observed epochs only in both cases; statistics are computed on the observed
epochs, in mm, pooled over the 1,000 cells. aligned - re-origin isolates the effect of the start date
(calendar position and patch-grid phase) from the effect of the shorter record.

Output: G:/Focus_Meeting/temporal_generalization_study/reorigin_test_final.csv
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
OUT = Path(r'G:/Focus_Meeting/temporal_generalization_study/reorigin_test_final.csv')
LOAD = ['NTAL', 'NTOL', 'HYDL']
OFFSETS = [0, 16, 32, 182, 365, 730, 1461]       # 16 = half a patch (patch-grid phase), 365/1461 = whole years
BATCH = 64

split = pd.read_csv(RUN / 'tables' / 'cell_split.csv')
test_ids = np.where(split.split.values == 'test')[0]
sc = np.random.default_rng(0 + 2).choice(test_ids, 1000, replace=False)
li = np.rint(89.5 - split.lat.values[sc]).astype(int); lj = np.rint(split.lon.values[sc] + 179.5).astype(int)

x, Y = None, None
for j, f in enumerate(FILES):
    ds = netCDF4.Dataset(f)
    v = ds['up'] if 'up' in ds.variables else ds['noise']
    scale = 1e-3 if getattr(v, 'units', 'm') == 'mm' else 1.0
    L = v.shape[0]
    if x is None:
        x = np.zeros((len(sc), L), np.float32); Y = np.empty((3, len(sc), L), np.float32)
    for t0 in range(0, L, 512):
        blk = np.ma.filled(v[t0:t0 + 512], np.nan).astype(np.float32)[:, li, lj].T * np.float32(scale)
        x[:, t0:t0 + blk.shape[1]] += blk
        if j < 3:
            Y[j, :, t0:t0 + blk.shape[1]] = blk * 1e3
    ds.close(); print('[data] read', f.name, flush=True)
x = x * 1e3                                                     # mm
assert np.isfinite(x).all()

model = PatchFormer(4, **ARCH)
model.load_state_dict(torch.load(CKPT, map_location='cpu', weights_only=False)); model.eval()


@torch.no_grad()
def run(xin, m):
    # xin, m: (n, L); normalize on observed epochs, zero elsewhere (Methods 3.5.2); returns (n, 3, L) mm
    n = m.sum(1, keepdims=True)
    mu = (xin * m).sum(1, keepdims=True) / n
    xc = np.where(m, xin - mu, 0.0)
    sd = np.sqrt((xc ** 2).sum(1, keepdims=True) / n) + 1e-6
    xn = (xc / sd).astype(np.float32)
    out = np.concatenate([model(torch.from_numpy(xn[b:b + BATCH, None])).numpy() for b in range(0, len(xn), BATCH)])
    return out[:, :3] * sd[:, None]


def stats(p, t, m):
    # pooled over cells and observed epochs; each series centred over its observed epochs
    res = {}
    for j, c in enumerate(LOAD):
        a, b = [], []
        for i in range(len(m)):
            pa, tb = p[i, j][m[i]], t[j, i][m[i]]
            a.append(pa - pa.mean()); b.append(tb - tb.mean())
        a, b = np.concatenate(a).astype(np.float64), np.concatenate(b).astype(np.float64)
        res[c] = dict(r=(a @ b) / np.sqrt((a @ a) * (b @ b)), rel_rmse_pct=100 * np.sqrt(((a - b) ** 2).mean()) / b.std(),
                      amp_ratio=a.std() / b.std(), rmse_mm=np.sqrt(((a - b) ** 2).mean()))
    return res


rows = []
for t0 in OFFSETS:
    Lr = L - t0
    # aligned: true calendar position, epochs < t0 unobserved
    m_al = np.zeros((len(sc), L), bool); m_al[:, t0:] = True
    p_al = run(x, m_al)
    s_al = stats(p_al, Y, m_al)
    # re-origin: the same epochs moved to index 0
    xr = np.zeros_like(x); xr[:, :Lr] = x[:, t0:]
    m_re = np.zeros((len(sc), L), bool); m_re[:, :Lr] = True
    p_re = run(xr, m_re)
    Yr = np.zeros_like(Y); Yr[:, :, :Lr] = Y[:, :, t0:]
    s_re = stats(p_re, Yr, m_re)
    for name, s in (('aligned', s_al), ('re-origin', s_re)):
        for c, v in s.items():
            rows.append(dict(offset_days=t0, placement=name, component=c, **v))
    print(f'[t0={t0}] aligned', {c: round(v['r'], 3) for c, v in s_al.items()},
          '| re-origin', {c: round(v['r'], 3) for c, v in s_re.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
print('saved', OUT)

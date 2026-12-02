r"""
noise_direct_1deg_analysis.py -- independent validation of the synthetic noise cube
    G:\ESMGFZ\DAILY_VERTICAL_1deg\Noise_1deg_Hector_direct.nc   ("Direct Hector 2.1 synthetic noise on 1-degree land cells")

The input file is opened read-only and never modified. No generation script / control file / log was available, so the
generation recipe is NOT known; the only documented inputs are the global attributes d_input, white_fraction_input,
powerlaw_fraction_input, sigma_drive_mm (read from the file, not hard-coded). Every statement about the recipe below is a
hypothesis tested against the data:

  H (Hector driving-noise convention, as established for the earlier cube in noise_hector_output_stats.py)
      x_t = sigma_d [ sqrt(phi_w) w_t + sqrt(phi_pl) (h * v)_t ],   h = impulse response of (1-B)^-d,
      w, v independent unit Gaussian white noise, filter started T0 days before the first epoch (TimeNoiseStart).
      T0 is unknown and is estimated from the ensemble variance profile E[x_t^2].

Output: G:\Focus_Meeting\noise_direct_1deg_analysis\   (tables/, figures/, cache/, logs)

Stages  (python noise_direct_1deg_analysis.py <stage> [...]; "all" runs them in order)
  scan      read the cube, structure/QC checks, per-cell statistics, ensemble moments            -> cache/, tables/
  theory    analytic expectations of recipe H, warm-up T0 from the variance profile, ensemble moment fit
  mc        full-size Monte Carlo of recipe H (same number of cells, placed in the same cells), same statistics
  spatial   neighbour / distance correlations, Moran's I, common mode, leading PC (file and MC null)
  whittle   per-cell Whittle fit of white + power-law (file and MC, identical estimator)
  reml      project REML estimator (noise_fraction.fit_station) on a seeded subset (file and MC)
  context   old aggregated 1-deg cube (Noise_1deg_Hector.nc) amplitudes; loading-file coverage (21,487 check)
  figures   maps (Robinson) and diagnostic plots, PNG 300 dpi + PDF
  tables    summary tables (csv + md)
"""
import os
import sys
import json
import time
import hashlib
import platform
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from pathlib import Path
import numpy as np
import pandas as pd

SRC = Path(r"G:\ESMGFZ\DAILY_VERTICAL_1deg\Noise_1deg_Hector_direct.nc")
OLD1 = Path(r"G:\ESMGFZ\DAILY_VERTICAL_1deg\Noise_1deg_Hector.nc")
LOADS = {k: Path(rf"G:\ESMGFZ\DAILY_VERTICAL_1deg\{k}_1deg.nc") for k in ("NTAL", "NTOL", "HYDL")}
LAND05 = Path(r"G:\ESMGFZ\DAILY_VERTICAL_05deg\land_mask_05deg.npy")
OUT = Path(r"G:\Focus_Meeting\noise_direct_1deg_analysis")
CACHE, TAB, FIG = OUT / "cache", OUT / "tables", OUT / "figures"
sys.path.insert(0, r"G:\Focus_Meeting")

SEED = 20261022
DT_YR = 1 / 365.25
NFFT = 1 << 15                    # >= 2N, linear autocovariance
KLAG = 1000
ACF_LAGS = [1, 2, 5, 10, 30, 100, 365, 1000]
VAL_PCT = [5, 10, 25, 50, 75, 90, 95]
# Lomb-Scargle set-up of the manuscript (Sect. 3.2.1) / residual_kappa_map.py: mean + annual + semiannual removed,
# 300 log-spaced frequencies, OLS slope of log10 P vs log10 f
N_LSF = 300
LS_BANDS = {"kappa_ls": (0.5, 52.0), "kappa_ls_low": (0.5, 10.0), "kappa_ls_high": (10.0, 52.0)}   # cycles / yr
# FFT periodogram (mean removed, no taper), slope of log-bin-averaged PSD
FFT_BANDS = {"kappa_fft_2to20yr": (0.05, 0.5), "kappa_fft_0p5to52": (0.5, 52.0), "kappa_fft_0p5to10": (0.5, 10.0),
             "kappa_fft_10to52": (10.0, 52.0), "kappa_fft_52to182": (52.0, 182.6)}
BATCH = 512


def log(msg):
    print(msg, flush=True)
    with open(OUT / "analysis_log.txt", "a", encoding="utf8") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")


# ============================================================================= file access
def open_src():
    import netCDF4 as nc
    ds = nc.Dataset(SRC, "r")
    need_attrs = ["d_input", "white_fraction_input", "powerlaw_fraction_input", "sigma_drive_mm", "noise_unit"]
    miss = [a for a in need_attrs if a not in ds.ncattrs()]
    if miss:
        raise SystemExit(f"required global attribute(s) missing: {miss}")
    for v in ("time", "lat", "lon", "up", "generated"):
        if v not in ds.variables:
            raise SystemExit(f"required variable '{v}' missing")
    if ds["up"].dimensions != ("time", "lat", "lon"):
        raise SystemExit(f"unexpected dimension order {ds['up'].dimensions}")
    return ds


def params():
    p = json.loads((CACHE / "params.json").read_text())
    return p


def unit_factor_to_mm(unit):
    u = str(unit).strip().lower()
    table = {"m": 1e3, "metre": 1e3, "metres": 1e3, "meter": 1e3, "meters": 1e3, "mm": 1.0, "millimetre": 1.0,
             "millimetres": 1.0, "millimeter": 1.0, "millimeters": 1.0}
    if u not in table:
        raise SystemExit(f"cannot interpret noise unit '{unit}'")
    return table[u]


def load_series(which="file"):
    d = np.load(CACHE / ("series_mm_f32.npy" if which == "file" else "mc_series_mm_f32.npy"), mmap_mode="r")
    return d


def geometry():
    g = np.load(CACHE / "geometry.npz")
    return {k: g[k] for k in g.files}


# ============================================================================= numerics shared by file and MC
def ls_setup(N):
    t = np.arange(N) * DT_YR
    w = 2 * np.pi * t
    A = np.column_stack([np.ones(N), np.sin(w), np.cos(w), np.sin(2 * w), np.cos(2 * w)])
    Q, _ = np.linalg.qr(A)
    f = np.logspace(np.log10(0.5), np.log10(52.0), N_LSF)
    om = 2 * np.pi * f
    wt = np.outer(om, t)
    tau = np.arctan2(np.sin(2 * wt).sum(1), np.cos(2 * wt).sum(1)) / (2 * om)
    arg = om[:, None] * (t[None, :] - tau[:, None])
    C, S = np.cos(arg), np.sin(arg)
    return dict(Q=Q, f=f, C=C, S=S, cc=(C ** 2).sum(1), ss=(S ** 2).sum(1))


def ls_kappa(Y, L):
    R = Y - (Y @ L["Q"]) @ L["Q"].T
    R = R - R.mean(1, keepdims=True)
    P = 0.5 * ((R @ L["C"].T) ** 2 / L["cc"] + (R @ L["S"].T) ** 2 / L["ss"])
    LP = np.log10(np.maximum(P, 1e-300))
    lf = np.log10(L["f"])
    out = {}
    for k, (f0, f1) in LS_BANDS.items():
        s = (L["f"] >= f0) & (L["f"] <= f1)
        x = lf[s] - lf[s].mean()
        out[k] = ((LP[:, s] - LP[:, s].mean(1, keepdims=True)) @ x) / (x @ x)
    return out


def fft_setup(N):
    f = np.fft.rfftfreq(N, d=DT_YR)[1:]                    # cycles / yr, Fourier frequencies j = 1..N//2
    edges = np.logspace(np.log10(f[0]) - 1e-9, np.log10(f[-1]) + 1e-9, 81)
    b = np.digitize(f, edges) - 1
    keep = np.bincount(b, minlength=80) > 0
    centres = np.array([np.exp(np.log(f[b == k]).mean()) if keep[k] else np.nan for k in range(80)])
    return dict(f=f, bin=b, keep=keep, fc=centres)


def periodogram(Z, N):
    """one-sided PSD [mm^2 / cpy] of mean-removed rows of Z at Fourier frequencies j=1..N//2."""
    X = np.fft.rfft(Z, N, axis=1)[:, 1:]
    P = 2 * DT_YR * np.abs(X) ** 2 / N
    if N % 2 == 0:
        P[:, -1] /= 2
    return P


def fft_kappa(P, F):
    nb = len(F["fc"])
    out = {}
    M = np.zeros((P.shape[0], nb))
    cnt = np.bincount(F["bin"], minlength=nb)
    for k in range(nb):
        if cnt[k]:
            M[:, k] = P[:, F["bin"] == k].mean(1)
    lf = np.log10(F["fc"])
    for name, (f0, f1) in FFT_BANDS.items():
        s = F["keep"] & (F["fc"] >= f0) & (F["fc"] <= f1)
        x = lf[s] - lf[s].mean()
        L = np.log10(M[:, s])
        out[name] = ((L - L.mean(1, keepdims=True)) @ x) / (x @ x)
    return out


def cell_statistics(Y, N, L, F):
    """Y (n, N) float64 in mm -> dict of per-cell statistics, periodogram sums for the ensemble."""
    m = Y.mean(1)
    Z = Y - m[:, None]
    v0 = (Z ** 2).mean(1)
    s0 = np.sqrt(v0)
    med = np.median(Y, 1)
    st = dict(mean=m, std0=s0, std1=np.sqrt(v0 * N / (N - 1)), var1=v0 * N / (N - 1), rms=np.sqrt((Y ** 2).mean(1)),
              mad=np.median(np.abs(Y - med[:, None]), 1), median=med, min=Y.min(1), max=Y.max(1),
              skew=(Z ** 3).mean(1) / s0 ** 3, exkurt=(Z ** 4).mean(1) / v0 ** 2 - 3)
    pc = np.percentile(Y, VAL_PCT, axis=1)
    for q, a in zip(VAL_PCT, pc):
        st[f"p{q}"] = a
    Fz = np.fft.rfft(Z, NFFT, axis=1)
    ac = np.fft.irfft(Fz * np.conj(Fz), NFFT, axis=1)[:, :KLAG + 1] / N
    for k in ACF_LAGS:
        st[f"acf{k}"] = ac[:, k] / ac[:, 0]
    st.update(ls_kappa(Y, L))
    P = periodogram(Z, N)
    st.update(fft_kappa(P, F))
    st["n_valid"] = np.isfinite(Y).sum(1)
    return st, ac.sum(0), P


def stats_pass(X, N, tag):
    """X (ncell, N) float32 mm (memmap ok) -> DataFrame of per-cell stats + ensemble arrays."""
    L, F = ls_setup(N), fft_setup(N)
    rows, acov, ens_s, ens_s2 = [], np.zeros(KLAG + 1), np.zeros(N), np.zeros(N)
    psd_sum, logpsd_sum = np.zeros(N // 2), np.zeros(N // 2)
    t0 = time.time()
    for i in range(0, len(X), BATCH):
        Y = np.asarray(X[i:i + BATCH], dtype=np.float64)
        st, a, P = cell_statistics(Y, N, L, F)
        rows.append(pd.DataFrame(st))
        acov += a
        ens_s += Y.sum(0); ens_s2 += (Y ** 2).sum(0)
        psd_sum += P.sum(0); logpsd_sum += np.log(P).sum(0)
        if (i // BATCH) % 10 == 0:
            log(f"  [{tag}] stats {i + len(Y)}/{len(X)}  {time.time() - t0:.0f} s")
    df = pd.concat(rows, ignore_index=True)
    ens = dict(ens_n=len(X), ens_s=ens_s, ens_s2=ens_s2, acov_sum=acov, psd_sum=psd_sum, logpsd_sum=logpsd_sum,
               f_cpy=F["f"])
    return df, ens


# ============================================================================= stage: scan
def scan():
    import netCDF4 as nc
    for d in (OUT, CACHE, TAB, FIG):
        d.mkdir(exist_ok=True)
    ds = open_src()
    meta = dict(file=str(SRC), size_bytes=SRC.stat().st_size, mtime=time.ctime(SRC.stat().st_mtime),
                format=ds.file_format, gattrs={k: (ds.getncattr(k).item() if hasattr(ds.getncattr(k), "item")
                                                   else ds.getncattr(k)) for k in ds.ncattrs()},
                dims={k: len(d) for k, d in ds.dimensions.items()},
                vars={k: dict(dims=v.dimensions, shape=v.shape, dtype=str(v.dtype), chunking=str(v.chunking()),
                              attrs={a: str(v.getncattr(a)) for a in v.ncattrs()}) for k, v in ds.variables.items()})
    tv = ds["time"]
    t = np.asarray(tv[:], float)
    dates = nc.num2date([t[0], t[-1]], tv.units, getattr(tv, "calendar", "standard"))
    lat = np.asarray(ds["lat"][:], float)
    lon = np.asarray(ds["lon"][:], float)
    meta["time"] = dict(units=tv.units, calendar=getattr(tv, "calendar", None), n=len(t), first=str(dates[0]),
                        last=str(dates[1]), steps=np.unique(np.diff(t)).tolist(),
                        expected_daily_epochs=int(round(t[-1] - t[0])) + 1)
    meta["lat"] = dict(first=lat[0], last=lat[-1], steps=np.unique(np.round(np.diff(lat), 6)).tolist())
    meta["lon"] = dict(first=lon[0], last=lon[-1], steps=np.unique(np.round(np.diff(lon), 6)).tolist())
    N, NY, NX = ds["up"].shape
    fac = unit_factor_to_mm(ds.getncattr("noise_unit"))
    if "units" in ds["up"].ncattrs():
        fac_v = unit_factor_to_mm(ds["up"].units)
        if fac_v != fac:
            raise SystemExit("variable units disagree with global noise_unit")
    meta["unit_conversion"] = f"x {fac:g} -> mm (from global attribute noise_unit='{ds.getncattr('noise_unit')}'; " \
                              f"variable 'up' has no units attribute)" if "units" not in ds["up"].ncattrs() else f"x {fac:g}"
    gen = np.ma.filled(ds["generated"][:], 255).astype(np.int16)
    meta["generated_values"] = {int(k): int(c) for k, c in zip(*np.unique(gen, return_counts=True))}
    v = ds["up"]
    v.set_auto_mask(False)
    n_fin = np.zeros((NY, NX), np.int32); n_nan = np.zeros((NY, NX), np.int32); n_inf = np.zeros((NY, NX), np.int32)
    gi = np.argwhere(gen == 1)
    order = np.lexsort((gi[:, 1], gi[:, 0]))
    gi = gi[order]
    X = np.lib.format.open_memmap(CACHE / "series_mm_f32.npy", "w+", np.float32, (len(gi), N))
    pos = 0
    t0 = time.time()
    for i0 in range(0, NY, 10):
        blk = v[:, i0:i0 + 10, :]                                       # (N, rows, NX) float32
        n_fin[i0:i0 + 10] = np.isfinite(blk).sum(0)
        n_nan[i0:i0 + 10] = np.isnan(blk).sum(0)
        n_inf[i0:i0 + 10] = np.isinf(blk).sum(0)
        sel = gi[(gi[:, 0] >= i0) & (gi[:, 0] < i0 + 10)]
        if len(sel):
            X[pos:pos + len(sel)] = (blk[:, sel[:, 0] - i0, sel[:, 1]].T * fac).astype(np.float32)
            pos += len(sel)
        log(f"  read rows {i0 + 10}/{NY}  {time.time() - t0:.0f} s")
    assert pos == len(gi)
    X.flush()
    ds.close()
    isgen = gen == 1
    meta["cells"] = dict(
        total=NY * NX, generated=int(isgen.sum()), not_generated=int((~isgen).sum()),
        generated_complete=int(((n_fin == N) & isgen).sum()),
        generated_with_nan=int(((n_nan > 0) & isgen).sum()), generated_with_inf=int(((n_inf > 0) & isgen).sum()),
        not_generated_all_nan=int(((n_nan == N) & ~isgen).sum()),
        not_generated_with_finite=int(((n_fin > 0) & ~isgen).sum()),
        total_nan_values=int(n_nan.sum()), total_inf_values=int(n_inf.sum()))
    # land fraction of each 1-deg cell from the 0.5-deg GLOBE-based land mask (Sect. 2.2.3 of the manuscript)
    l05 = np.load(LAND05)
    if l05.shape != (2 * NY, 2 * NX):
        raise SystemExit("0.5-deg land mask does not nest in the 1-deg grid")
    landfrac = l05.reshape(NY, 2, NX, 2).mean((1, 3))
    meta["land_mask"] = dict(source=str(LAND05), note="0.5-deg GLOBE-based land mask of the manuscript; 1-deg land fraction"
                             " = mean of the 2x2 sub-cells (orientation: lat 89.75..-89.75, lon -179.75..179.75)",
                             cells_landfrac_gt0=int((landfrac > 0).sum()), cells_landfrac_1=int((landfrac == 1).sum()),
                             generated_and_landfrac_gt0=int((isgen & (landfrac > 0)).sum()),
                             generated_and_landfrac_0=int((isgen & (landfrac == 0)).sum()),
                             landfrac_gt0_not_generated=int((~isgen & (landfrac > 0)).sum()),
                             generated_landfrac_1=int((isgen & (landfrac == 1)).sum()),
                             generated_coastal_0_lt_f_lt_1=int((isgen & (landfrac > 0) & (landfrac < 1)).sum()))
    # geometry of generated cells
    lat_c, lon_c = lat[gi[:, 0]], lon[gi[:, 1]]
    np.savez(CACHE / "geometry.npz", lat=lat, lon=lon, gi=gi, lat_c=lat_c, lon_c=lon_c,
             landfrac=landfrac, landfrac_c=landfrac[gi[:, 0], gi[:, 1]], generated=isgen, n_finite=n_fin)
    p = dict(N=int(N), NY=int(NY), NX=int(NX), d=float(meta["gattrs"]["d_input"]),
             phi_w=float(meta["gattrs"]["white_fraction_input"]), phi_pl=float(meta["gattrs"]["powerlaw_fraction_input"]),
             sig_d=float(meta["gattrs"]["sigma_drive_mm"]), unit_factor_to_mm=fac, n_cells=int(len(gi)))
    (CACHE / "params.json").write_text(json.dumps(p, indent=2))
    # duplicates
    Xr = load_series()
    h_raw, h_norm = {}, {}
    for k in range(len(Xr)):
        y = np.asarray(Xr[k], np.float64)
        h_raw.setdefault(hashlib.md5(Xr[k].tobytes()).hexdigest(), []).append(k)
        z = (y - y.mean()) / y.std()
        h_norm.setdefault(np.round(z[:64], 4).tobytes(), []).append(k)
    meta["duplicates"] = dict(identical_series=int(sum(len(c) - 1 for c in h_raw.values() if len(c) > 1)),
                              identical_after_standardisation_first64=int(sum(len(c) - 1 for c in h_norm.values() if len(c) > 1)))
    (OUT / "dataset_metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    log(json.dumps(meta["cells"], indent=1)); log(json.dumps(meta["land_mask"], indent=1)); log(json.dumps(meta["duplicates"]))


def stats():
    p = params(); g = geometry()
    df, ens = stats_pass(load_series("file"), p["N"], "file")
    df.insert(0, "lat", g["lat_c"]); df.insert(1, "lon", g["lon_c"]); df.insert(2, "landfrac", g["landfrac_c"])
    df.to_csv(TAB / "per_cell_statistics_file.csv", index=False, float_format="%.6g")
    np.savez(CACHE / "ensemble_file.npz", **ens)


# ============================================================================= recipe H: analytic expectations
def pl_h(d, m):
    h = np.empty(m); h[0] = 1.0
    k = np.arange(1, m)
    h[1:] = np.cumprod((d + k - 1) / k)
    return h


def pl_ns_moments(d, T0, N, K=KLAG):
    """unit-driving power-law part of recipe H with filter warm-up T0. Returns E[p_t^2] (t<N), E[c_hat(k)] (k<=K,
    sample autocovariance about the sample mean, 1/N), and Var(sample mean)."""
    M = N + T0
    h = pl_h(d, M + N)
    R = np.zeros(N); diag_sum = np.zeros(N); var_t = None
    for k in range(N):
        A = np.cumsum(h[:M] * h[k:k + M])[T0:T0 + N - k]
        if k == 0:
            var_t = A.copy()
        diag_sum[k] = A.sum()
        R[:N - k] += A
        if k:
            R[k:] += A
    Q = R.sum()
    cR = np.concatenate([[0], np.cumsum(R)])
    kk = np.arange(K + 1); nk = N - kk
    sumR = cR[nk] + (cR[N] - cR[kk])
    return var_t, (diag_sum[:K + 1] - sumR / N + nk * Q / N ** 2) / N, Q / N ** 2


def white_sample_acov(sw2, N, K=KLAG):
    e = np.zeros(K + 1)
    e[0] = sw2 * (1 - 1 / N)
    e[1:] = -sw2 * (N - np.arange(1, K + 1)) / N ** 2
    return e


def hector_psd(f_cpy, sw2, sd2, d):
    """one-sided PSD [mm^2/cpy] of sw2 white + sd2 * (1-B)^-d driven power law (stationary), dt = 1 day."""
    return 2 * DT_YR * (sw2 + sd2 / (2 * np.sin(np.pi * f_cpy * DT_YR)) ** (2 * d))


def theory():
    from scipy.optimize import least_squares
    from scipy.special import gammaln
    p = params(); N = p["N"]
    sw2, sd2 = p["sig_d"] ** 2 * p["phi_w"], p["sig_d"] ** 2 * p["phi_pl"]
    e = np.load(CACHE / "ensemble_file.npz")
    ev = e["ens_s2"] / e["ens_n"]                       # E[x_t^2] across cells (raw, not demeaned)
    c = e["acov_sum"] / e["ens_n"]
    # --- warm-up T0 from the variance profile, both with d fixed to d_input and with d free
    cands = [0, 50, 100, 250, 500, 750, 1000, 1500, 2000, 3000, 5000, 10000, 30000, 100000]
    rows = []
    for T0 in cands:
        h2 = np.cumsum(pl_h(p["d"], T0 + N) ** 2)[T0:T0 + N]
        Xd = np.column_stack([np.ones(N), h2])
        coef, *_ = np.linalg.lstsq(Xd, ev, rcond=None)
        pred_in = sw2 + sd2 * h2
        rows.append(dict(T0=T0, rss_free_scales=float(np.sum((Xd @ coef - ev) ** 2)), s_w2_fit=coef[0], s_d2_fit=coef[1],
                         rss_input_params=float(np.sum((pred_in - ev) ** 2)),
                         ev_first365_obs=float(ev[:365].mean()), ev_last365_obs=float(ev[-365:].mean()),
                         ev_first365_input=float(pred_in[:365].mean()), ev_last365_input=float(pred_in[-365:].mean())))
    t0tab = pd.DataFrame(rows)
    t0tab.to_csv(TAB / "warmup_T0_variance_profile.csv", index=False, float_format="%.6g")
    T0b = int(t0tab.T0[t0tab.rss_free_scales.idxmin()])
    T0i = int(t0tab.T0[t0tab.rss_input_params.idxmin()])
    log(t0tab.to_string())
    # --- analytic expectations of recipe H with the input parameters for several T0
    exp_rows = []
    g_inf = float(np.exp(gammaln(1 - 2 * p["d"]) - 2 * gammaln(1 - p["d"])))
    for T0 in sorted(set([0, 1000, T0b, T0i, 10000, 100000])):
        vt, ec, vm = pl_ns_moments(p["d"], T0, N, K=1)
        es = sw2 * (1 - 1 / N) + sd2 * ec[0]
        exp_rows.append(dict(T0=T0, E_sample_var=es, sqrt_E_sample_var=np.sqrt(es),
                             E_white_part=sw2 * (1 - 1 / N), E_pl_part=sd2 * ec[0],
                             white_share_of_E_sample_var=sw2 * (1 - 1 / N) / es,
                             E_lag1_autocov=-sw2 * (N - 1) / N ** 2 + sd2 * ec[1], E_lag1_acf_ratio=(-sw2 * (N - 1) / N ** 2 + sd2 * ec[1]) / es,
                             sd_of_temporal_mean=np.sqrt(sw2 / N + sd2 * vm),
                             E_x2_first_epoch=sw2 + sd2 * vt[0], E_x2_last_epoch=sw2 + sd2 * vt[-1]))
    expt = pd.DataFrame(exp_rows)
    stationary = dict(g_inf=g_inf, var_stationary=sw2 + sd2 * g_inf, std_stationary=np.sqrt(sw2 + sd2 * g_inf),
                      white_share_stationary=sw2 / (sw2 + sd2 * g_inf),
                      white_share_reml_convention_8401=sw2 / (sw2 + sd2 * np.sum(pl_h(p["d"], N) ** 2)),
                      sum_h2_8401=float(np.sum(pl_h(p["d"], N) ** 2)))
    expt.to_csv(TAB / "recipe_expectations.csv", index=False, float_format="%.6g")
    log(expt.to_string()); log(json.dumps(stationary, indent=1))
    # --- ensemble moment fit (sw2, sd2, d) to the mean sample autocovariance, non-stationary model with T0b
    lags = np.unique(np.concatenate([np.arange(0, 31), np.round(np.logspace(np.log10(31), np.log10(KLAG), 40)).astype(int)]))
    cache = {}

    def pl_part(d):
        key = round(float(d), 6)
        if key not in cache:
            cache[key] = pl_ns_moments(d, T0b, N)[1]
        return cache[key]

    def model(q):
        return white_sample_acov(q[0], N) + q[1] * pl_part(q[2])

    res = least_squares(lambda q: (model(q)[lags] - c[lags]) / c[0], x0=[sw2, sd2, p["d"]],
                        bounds=([0, 0, 0.05], [200, 200, 0.75]), diff_step=1e-4)
    J = res.jac
    cov = np.linalg.pinv(J.T @ J) * np.sum(res.fun ** 2) / max(len(lags) - 3, 1)
    fsw2, fsd2, fd = res.x
    es = model(res.x)[0]
    pin = model([sw2, sd2, p["d"]])
    mf = dict(T0=T0b, n_cells=int(e["ens_n"]), sigma_w2=fsw2, sigma_pl_drive2=fsd2, d=fd, kappa=-2 * fd,
              sigma_drive=float(np.sqrt(fsw2 + fsd2)), phi_w_drive=float(fsw2 / (fsw2 + fsd2)),
              se_sigma_w2=float(np.sqrt(cov[0, 0])), se_sigma_pl2=float(np.sqrt(cov[1, 1])), se_d=float(np.sqrt(cov[2, 2])),
              white_share_E_sample_var=float(fsw2 * (1 - 1 / N) / es), rms_rel_misfit=float(np.sqrt(np.mean(res.fun ** 2))),
              c0_obs=float(c[0]), c1_obs=float(c[1]), c0_input=float(pin[0]), c1_input=float(pin[1]),
              rms_rel_misfit_input=float(np.sqrt(np.mean(((pin[lags] - c[lags]) / c[0]) ** 2))),
              note="moment fit; SEs from the LS Jacobian treat lag residuals as independent (optimistic)")
    np.savez(CACHE / "ensemble_acov_model.npz", lags=np.arange(KLAG + 1), observed=c, fitted=model(res.x), input=pin)
    out = dict(T0_best_free_scales=T0b, T0_best_input_params=T0i, stationary=stationary, moment_fit=mf)
    (TAB / "theory_and_moment_fit.json").write_text(json.dumps(out, indent=2, default=float))
    log(json.dumps(mf, indent=1))


# ============================================================================= stage: Monte Carlo of recipe H
def simulate(nsim, T0, rng, N, sig_d, phi_w, phi_pl, d):
    m = N + T0
    h = pl_h(d, m)
    nf = 1 << int(np.ceil(np.log2(2 * m)))
    H = np.fft.rfft(h, nf)
    W = rng.standard_normal((nsim, N)) * sig_d * np.sqrt(phi_w)
    Pl = np.empty((nsim, N))
    step = max(1, int(2e8 // (16 * nf)))
    for i in range(0, nsim, step):
        V = rng.standard_normal((min(step, nsim - i), m))
        Pl[i:i + step] = np.fft.irfft(np.fft.rfft(V, nf, axis=1) * H, nf, axis=1)[:, T0:m] * sig_d * np.sqrt(phi_pl)
    return W, Pl


def mc():
    p = params(); N = p["N"]; n = p["n_cells"]
    th = json.loads((TAB / "theory_and_moment_fit.json").read_text())
    T0 = int(th["T0_best_free_scales"])
    rng = np.random.default_rng(SEED)
    X = np.lib.format.open_memmap(CACHE / "mc_series_mm_f32.npy", "w+", np.float32, (n, N))
    comp = []
    for i in range(0, n, 1000):
        k = min(1000, n - i)
        W, Pl = simulate(k, T0, rng, N, p["sig_d"], p["phi_w"], p["phi_pl"], p["d"])
        Y = W + Pl
        X[i:i + k] = Y.astype(np.float32)
        vw, vp, vt = W.var(1), Pl.var(1), Y.var(1)
        cwp = ((W - W.mean(1, keepdims=True)) * (Pl - Pl.mean(1, keepdims=True))).mean(1)
        comp.append(pd.DataFrame(dict(var_white=vw, var_pl=vp, cov_wp=cwp, var_total=vt, share_white=vw / vt,
                                      share_pl=vp / vt, share_cross=2 * cwp / vt)))
        log(f"  MC {i + k}/{n}")
    X.flush()
    pd.concat(comp, ignore_index=True).to_csv(TAB / "mc_realised_component_variances.csv", index=False, float_format="%.6g")
    # T0 sensitivity of the amplitude (small MCs)
    rows = []
    for T0s in (0, 1000, 10000, 100000):
        W, Pl = simulate(1000, T0s, np.random.default_rng(SEED + 7 + T0s), N, p["sig_d"], p["phi_w"], p["phi_pl"], p["d"])
        Y = W + Pl
        s = Y.std(1)
        rows.append(dict(T0=T0s, n=1000, std_mean=s.mean(), std_median=np.median(s), std_p5=np.percentile(s, 5),
                         std_p95=np.percentile(s, 95), share_white_median=np.median(W.var(1) / Y.var(1)),
                         mean_sd=Y.mean(1).std()))
    pd.DataFrame(rows).to_csv(TAB / "mc_T0_sensitivity.csv", index=False, float_format="%.6g")
    log(pd.DataFrame(rows).to_string())
    g = geometry()
    df, ens = stats_pass(load_series("mc"), N, "mc")
    df.insert(0, "lat", g["lat_c"]); df.insert(1, "lon", g["lon_c"]); df.insert(2, "landfrac", g["landfrac_c"])
    df.to_csv(TAB / "per_cell_statistics_mc.csv", index=False, float_format="%.6g")
    np.savez(CACHE / "ensemble_mc.npz", **ens)
    (CACHE / "mc_settings.json").write_text(json.dumps(dict(seed=SEED, T0=T0, recipe="H", n=n), indent=2))


# ============================================================================= stage: spatial dependence
def haversine(lat1, lon1, lat2, lon2):
    r = np.pi / 180
    a = np.sin((lat2 - lat1) * r / 2) ** 2 + np.cos(lat1 * r) * np.cos(lat2 * r) * np.sin((lon2 - lon1) * r / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def pair_lists(g, maxlag=10):
    NY, NX = g["generated"].shape
    idx = np.full((NY, NX), -1, np.int64)
    idx[g["gi"][:, 0], g["gi"][:, 1]] = np.arange(len(g["gi"]))
    pairs = {}
    for k in range(1, maxlag + 1):
        a = idx; b = np.roll(idx, -k, axis=1)                       # zonal, wraps across the dateline
        m = (a >= 0) & (b >= 0)
        pairs[f"zonal_{k}"] = np.column_stack([a[m], b[m]])
        a = idx[:-k]; b = idx[k:]
        m = (a >= 0) & (b >= 0)
        pairs[f"merid_{k}"] = np.column_stack([a[m], b[m]])
    for name, sh in (("diag_ne", -1), ("diag_nw", 1)):
        a = idx[1:]; b = np.roll(idx, sh, axis=1)[:-1]
        m = (a >= 0) & (b >= 0)
        pairs[name] = np.column_stack([a[m], b[m]])
    rng = np.random.default_rng(SEED + 3)
    n = len(g["gi"])
    rp = rng.integers(0, n, (200000, 2))
    rp = rp[rp[:, 0] != rp[:, 1]]
    pairs["random"] = rp
    return pairs


def standardised(X):
    Z = np.empty(X.shape, np.float32)
    for i in range(0, len(X), 2048):
        Y = np.asarray(X[i:i + 2048], np.float64)
        Y = Y - Y.mean(1, keepdims=True)
        Z[i:i + 2048] = (Y / Y.std(1, keepdims=True)).astype(np.float32)
    return Z


def pair_corr(Z, P):
    r = np.empty(len(P))
    for i in range(0, len(P), 4096):
        q = P[i:i + 4096]
        r[i:i + 4096] = np.einsum("ij,ij->i", Z[q[:, 0]], Z[q[:, 1]], dtype=np.float64) / Z.shape[1]
    return r


def morans_i(v, nb_pairs):
    z = v - v.mean()
    num = 2 * np.sum(z[nb_pairs[:, 0]] * z[nb_pairs[:, 1]])
    return len(v) / (2 * len(nb_pairs)) * num / np.sum(z ** 2)


def leading_pc(Z, rng, iters=40):
    v = rng.standard_normal(Z.shape[0]).astype(np.float32)
    v /= np.linalg.norm(v)
    lam = 0.0
    for _ in range(iters):
        u = Z.T @ v
        w = (Z @ u) / Z.shape[1]
        lam = float(v @ w)
        v = w / np.linalg.norm(w)
    return lam


def spatial():
    p = params(); g = geometry()
    pairs = pair_lists(g)
    nb = np.concatenate([pairs["zonal_1"], pairs["merid_1"], pairs["diag_ne"], pairs["diag_nw"]])
    w_area = np.cos(np.deg2rad(g["lat_c"]))
    res, rr = [], {}
    for tag in ("file", "mc"):
        X = load_series(tag)
        Z = standardised(X)
        for name, P in pairs.items():
            r = pair_corr(Z, P)
            dist = haversine(g["lat_c"][P[:, 0]], g["lon_c"][P[:, 0]], g["lat_c"][P[:, 1]], g["lon_c"][P[:, 1]])
            rr[f"{tag}_{name}"] = r
            rr[f"{tag}_{name}_dist"] = dist
            res.append(dict(source=tag, pairs=name, n=len(r), mean_r=r.mean(), sd_r=r.std(ddof=1), median_r=np.median(r),
                            p2_5=np.percentile(r, 2.5), p97_5=np.percentile(r, 97.5), max_abs_r=np.abs(r).max(),
                            frac_abs_gt_0p1=np.mean(np.abs(r) > 0.1), median_dist_km=np.median(dist)))
            log(f"  {tag} {name}: n={len(r)} mean r={r.mean():+.4f} sd={r.std():.4f}")
        # common mode
        s0 = np.zeros(p["N"]); s1 = np.zeros(p["N"]); var_sum0 = 0.0; var_sum1 = 0.0
        for i in range(0, len(X), 2048):
            Y = np.asarray(X[i:i + 2048], np.float64)
            w = w_area[i:i + 2048]
            s0 += Y.sum(0); s1 += (w[:, None] * Y).sum(0)
            v = Y.var(1)
            var_sum0 += v.sum(); var_sum1 += (w ** 2 * v).sum()
        n = len(X)
        m_eq, m_ar = s0 / n, s1 / w_area.sum()
        lam = leading_pc(Z, np.random.default_rng(SEED + 5))
        cm = dict(source=tag, n_cells=n, std_mean_series_equal=m_eq.std(), expected_std_indep_equal=np.sqrt(var_sum0) / n,
                  std_mean_series_area=m_ar.std(), expected_std_indep_area=np.sqrt(var_sum1) / w_area.sum(),
                  leading_eigenvalue_corr=lam, leading_eigenvalue_share=lam / n)
        cm["ratio_equal"] = cm["std_mean_series_equal"] / cm["expected_std_indep_equal"]
        cm["ratio_area"] = cm["std_mean_series_area"] / cm["expected_std_indep_area"]
        np.save(CACHE / f"common_mode_{tag}.npy", np.vstack([m_eq, m_ar]))
        res.append(dict(source=tag, pairs="common_mode", **{k: v for k, v in cm.items() if k != "source"}))
        log(json.dumps({k: (float(v) if not isinstance(v, str) else v) for k, v in cm.items()}))
        del Z
    # Moran's I of per-cell statistics (file vs MC)
    mor = []
    for tag in ("file", "mc"):
        df = pd.read_csv(TAB / f"per_cell_statistics_{tag}.csv")
        for col in ("std1", "mean", "acf1", "kappa_ls", "skew"):
            mor.append(dict(source=tag, statistic=col, morans_I=morans_i(df[col].to_numpy(), nb), n_cells=len(df),
                            n_neighbour_pairs=len(nb)))
    pd.DataFrame(mor).to_csv(TAB / "morans_I.csv", index=False, float_format="%.6g")
    log(pd.DataFrame(mor).to_string())
    pd.DataFrame(res).to_csv(TAB / "spatial_dependence.csv", index=False, float_format="%.6g")
    np.savez_compressed(CACHE / "pair_correlations.npz", **rr)


# ============================================================================= stage: Whittle fit
def _whittle_batch(args):
    import os as _os
    _os.environ["OMP_NUM_THREADS"] = "1"
    from scipy.optimize import minimize
    Y, N = args
    Y = Y - Y.mean(1, keepdims=True)
    X = np.fft.rfft(Y, N, axis=1)[:, 1:(N - 1) // 2 + 1]               # j = 1..floor((N-1)/2), exclude Nyquist
    I = np.abs(X) ** 2 / (2 * np.pi * N)                              # periodogram, spectral density per rad/sample
    om = 2 * np.pi * np.arange(1, I.shape[1] + 1) / N
    lu = np.log(np.abs(2 * np.sin(om / 2)))
    out = []
    for y in I:
        def f(q):
            la, lb, d = q
            a, b = np.exp(la), np.exp(lb)
            g = np.exp(-2 * d * lu)
            S = a + b * g
            r = 1 / S - y / S ** 2
            val = np.sum(np.log(S) + y / S)
            grad = np.array([np.sum(r * a), np.sum(r * b * g), np.sum(r * b * g * (-2 * lu))])
            return val, grad
        a0 = np.mean(y[-500:]) * 0.7
        best = None
        for d0 in (0.3, 0.5):
            r = minimize(f, x0=[np.log(a0), np.log(a0 * 0.5), d0], jac=True, method="L-BFGS-B",
                         bounds=[(-30, 20), (-30, 20), (-0.45, 1.2)])
            if best is None or r.fun < best.fun:
                best = r
        la, lb, d = best.x
        a, b = np.exp(la), np.exp(lb)
        S = a + b * np.exp(-2 * d * lu)
        ratio = y / S
        # observed Fisher information (numerical Hessian of the Whittle nll) -> SE of d and phi
        H = np.zeros((3, 3)); h = 1e-4
        for i in range(3):
            e = np.zeros(3); e[i] = h
            H[i] = (f(best.x + e)[1] - f(best.x - e)[1]) / (2 * h)
        try:
            C = np.linalg.inv(0.5 * (H + H.T))
            se_d = float(np.sqrt(C[2, 2])) if C[2, 2] > 0 else np.nan
            gphi = np.array([a * b / (a + b) ** 2, -a * b / (a + b) ** 2, 0.0])     # d phi / d(la, lb, d)
            se_phi = float(np.sqrt(gphi @ C @ gphi)) if gphi @ C @ gphi > 0 else np.nan
        except np.linalg.LinAlgError:
            se_d = se_phi = np.nan
        out.append((2 * np.pi * a, 2 * np.pi * b, d, best.fun, int(best.success), int(best.nit), ratio.mean(),
                    np.median(ratio), se_d, se_phi, int(d <= -0.449 or d >= 1.199)))
    return out


def whittle():
    from multiprocessing import Pool
    p = params(); N = p["N"]
    cols = ["w_sigma_w2", "w_sigma_pl2_drive", "w_d", "w_nll", "w_success", "w_nit", "w_ratio_mean", "w_ratio_median",
            "w_se_d", "w_se_phi_drive", "w_at_bound"]
    for tag in ("file", "mc"):
        X = load_series(tag)
        jobs = [(np.asarray(X[i:i + 256], np.float64), N) for i in range(0, len(X), 256)]
        t0 = time.time(); res = []
        with Pool(os.cpu_count()) as pool:
            for k, r in enumerate(pool.imap(_whittle_batch, jobs), 1):
                res.extend(r)
                if k % 10 == 0:
                    log(f"  whittle {tag} {k}/{len(jobs)} batches  {time.time() - t0:.0f} s")
        df = pd.DataFrame(res, columns=cols)
        v1 = pd.read_csv(TAB / f"per_cell_statistics_{tag}.csv", usecols=["var1"])["var1"].to_numpy()
        df["w_kappa"] = -2 * df.w_d
        df["w_phi_w_drive"] = df.w_sigma_w2 / (df.w_sigma_w2 + df.w_sigma_pl2_drive)
        df["w_white_share_sample_var"] = df.w_sigma_w2 * (1 - 1 / N) / v1
        df["w_pl_share_sample_var"] = 1 - df.w_white_share_sample_var
        df["w_sigma_drive"] = np.sqrt(df.w_sigma_w2 + df.w_sigma_pl2_drive)
        df.to_csv(TAB / f"whittle_{tag}.csv", index=False, float_format="%.6g")
        log(f"  whittle {tag}: " + df.describe().T[["mean", "50%", "std"]].to_string())


# ============================================================================= stage: REML (project estimator)
def _reml_one(args):
    import noise_fraction as nf
    tag, idx, y = args
    st = nf.Station(np.arange(len(y)), y.astype(float))
    t0 = time.time()
    f = nf.fit_station(st)
    f.update(source=tag, idx=idx, fit_seconds=time.time() - t0)
    return f


def reml(n_file=240, n_mc=120):
    from multiprocessing import Pool
    rng = np.random.default_rng(SEED + 11)
    p = params()
    pick_f = np.sort(rng.choice(p["n_cells"], n_file, replace=False))
    pick_m = np.sort(rng.choice(p["n_cells"], n_mc, replace=False))
    Xf, Xm = load_series("file"), load_series("mc")
    jobs = [("file", int(k), np.asarray(Xf[k], float)) for k in pick_f] + [("mc", int(k), np.asarray(Xm[k], float)) for k in pick_m]
    part = CACHE / "_reml_partial.csv"
    done = set()
    if part.exists():
        q = pd.read_csv(part); done = set(zip(q.source, q.idx))
    jobs = [j for j in jobs if (j[0], j[1]) not in done]
    log(f"{len(jobs)} REML fits to do")
    t0, buf = time.time(), []
    with Pool(os.cpu_count()) as pool:
        for i, r in enumerate(pool.imap_unordered(_reml_one, jobs, chunksize=1), 1):
            buf.append(r)
            if i % 16 == 0 or i == len(jobs):
                pd.DataFrame(buf).to_csv(part, mode="a", header=not part.exists(), index=False); buf = []
                el = time.time() - t0
                log(f"  REML {i}/{len(jobs)}  {el / 60:.1f} min  eta {el / i * (len(jobs) - i) / 60:.1f} min")
    df = pd.read_csv(part).drop_duplicates(["source", "idx"], keep="last")
    g = geometry()
    df["lat"] = g["lat_c"][df.idx]; df["lon"] = g["lon_c"][df.idx]
    df.loc[df.source != "file", ["lat", "lon"]] = np.nan
    df.to_csv(TAB / "reml_fits.csv", index=False, float_format="%.6g")


# ============================================================================= stage: context (old cube, loading coverage)
def context():
    import netCDF4 as nc
    g = geometry(); p = params()
    out = {}
    # loading-file coverage at the first epoch (candidate-cell count of Sect. 3.3)
    fin = {}
    for k, f in LOADS.items():
        ds = nc.Dataset(f); v = ds["up"]; v.set_auto_mask(False)
        a = v[0]; b = v[-1]
        fin[k] = np.isfinite(a) & np.isfinite(b)
        ds.close()
    ds = nc.Dataset(OLD1); v = ds["up"]; v.set_auto_mask(False)
    NT, NY, NX = v.shape
    s = np.zeros((NY, NX)); s2 = np.zeros((NY, NX)); nfin = np.zeros((NY, NX), np.int32)
    for i in range(0, NT, 256):
        a = np.asarray(v[i:i + 256], np.float64) * 1e3                 # metres -> mm (variable units 'm')
        m = np.isfinite(a)
        nfin += m.sum(0); a = np.where(m, a, 0)
        s += a.sum(0); s2 += (a ** 2).sum(0)
    vf = np.asarray(ds["valid_fraction"][:], float) if "valid_fraction" in ds.variables else None
    ds.close()
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s / nfin
        std_old = np.sqrt((s2 / nfin - mean ** 2) * nfin / (nfin - 1))
    old_valid = nfin == NT
    fin["NOISE_OLD1"] = old_valid
    fin["NOISE_DIRECT"] = g["generated"]
    allload = fin["NTAL"] & fin["NTOL"] & fin["HYDL"]
    lf = g["landfrac"]
    out["coverage"] = dict(
        NTAL=int(fin["NTAL"].sum()), NTOL=int(fin["NTOL"].sum()), HYDL=int(fin["HYDL"].sum()), all_three_loads=int(allload.sum()),
        old_noise_valid=int(old_valid.sum()), all_three_and_old_noise=int((allload & old_valid).sum()),
        direct_generated=int(g["generated"].sum()), all_three_and_direct=int((allload & g["generated"]).sum()),
        direct_not_in_loads=int((g["generated"] & ~allload).sum()), loads_not_in_direct=int((allload & ~g["generated"]).sum()),
        old_valid_and_direct=int((old_valid & g["generated"]).sum()), old_valid_not_direct=int((old_valid & ~g["generated"]).sum()),
        direct_not_old_valid=int((g["generated"] & ~old_valid).sum()))
    def desc(x):
        x = x[np.isfinite(x)]
        if len(x) == 0:
            return dict(n=0)
        return dict(n=int(len(x)), mean=float(x.mean()), median=float(np.median(x)), p5=float(np.percentile(x, 5)),
                    p95=float(np.percentile(x, 95)))
    out["old_1deg_std_mm"] = dict(all_valid=desc(std_old[old_valid]), full_land=desc(std_old[old_valid & (lf == 1)]),
                                  coastal_0_lt_f_lt_1=desc(std_old[old_valid & (lf > 0) & (lf < 1)]),
                                  landfrac_0=desc(std_old[old_valid & (lf == 0)]))
    if vf is not None:
        out["old_valid_fraction_vs_landfrac_maxabsdiff"] = float(np.nanmax(np.abs(np.where(old_valid, vf - lf, np.nan))))
    np.save(CACHE / "old_1deg_std_mm.npy", np.where(old_valid, std_old, np.nan))
    (TAB / "context_old_cube_and_coverage.json").write_text(json.dumps(out, indent=2))
    log(json.dumps(out, indent=1))


# ============================================================================= stage: tables
def describe(x):
    x = pd.Series(np.asarray(x, float)).dropna()
    q = x.quantile([.05, .10, .25, .5, .75, .90, .95])
    return dict(n=len(x), mean=x.mean(), sd=x.std(ddof=1), min=x.min(), p5=q[.05], p10=q[.10], p25=q[.25], median=q[.5],
                p75=q[.75], p90=q[.90], p95=q[.95], max=x.max())


def tables():
    rows = []
    pops = {"all_generated": lambda d: d.index == d.index, "full_land_f1": lambda d: d.landfrac == 1,
            "coastal_0<f<1": lambda d: (d.landfrac > 0) & (d.landfrac < 1), "landfrac_0": lambda d: d.landfrac == 0,
            "abs_lat_le_60": lambda d: d.lat.abs() <= 60, "lat_lt_-60": lambda d: d.lat < -60}
    units = dict(mean="mm", std0="mm", std1="mm", var1="mm^2", rms="mm", mad="mm", median="mm", min="mm", max="mm",
                 skew="-", exkurt="-", n_valid="days")
    for tag in ("file", "mc"):
        d = pd.read_csv(TAB / f"per_cell_statistics_{tag}.csv")
        w = pd.read_csv(TAB / f"whittle_{tag}.csv") if (TAB / f"whittle_{tag}.csv").exists() else None
        if w is not None:
            d = pd.concat([d, w], axis=1)
        for pname, sel in pops.items():
            dd = d[sel(d)]
            for col in [c for c in d.columns if c not in ("lat", "lon", "landfrac")]:
                if dd[col].notna().sum() == 0:
                    continue
                rows.append(dict(source=tag, population=pname, statistic=col, unit=units.get(col, "-" if not col.startswith("p") else "mm"),
                                 **describe(dd[col])))
    s = pd.DataFrame(rows)
    s.to_csv(TAB / "summary_statistics.csv", index=False, float_format="%.6g")
    # pooled statistics (distinct from mean of cell-wise std)
    pooled = []
    for tag in ("file", "mc"):
        X = load_series(tag)
        n = 0; s1 = 0.0; s2 = 0.0
        for i in range(0, len(X), 2048):
            Y = np.asarray(X[i:i + 2048], np.float64); n += Y.size; s1 += Y.sum(); s2 += (Y ** 2).sum()
        m = s1 / n
        pooled.append(dict(source=tag, n_values=n, pooled_mean_mm=m, pooled_std_mm=np.sqrt(s2 / n - m ** 2), pooled_rms_mm=np.sqrt(s2 / n)))
    pd.DataFrame(pooled).to_csv(TAB / "pooled_statistics.csv", index=False, float_format="%.6g")
    log(pd.DataFrame(pooled).to_string())


# ============================================================================= stage: figures
def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.titlelocation": "left"})
    g = geometry(); p = params(); N = p["N"]
    lat, lon = g["lat"], g["lon"]
    lat_e = np.concatenate([[lat[0] + 0.5], lat - 0.5])               # cell edges from 1-deg centres
    lon_e = np.concatenate([lon - 0.5, [lon[-1] + 0.5]])
    F = {t: pd.read_csv(TAB / f"per_cell_statistics_{t}.csv") for t in ("file", "mc")}
    W = {t: pd.read_csv(TAB / f"whittle_{t}.csv") for t in ("file", "mc")}
    land50 = cfeature.NaturalEarthFeature("physical", "land", "50m")
    coast50 = cfeature.NaturalEarthFeature("physical", "coastline", "50m")
    bord50 = cfeature.NaturalEarthFeature("cultural", "admin_0_boundary_lines_land", "50m")

    def grid(vals):
        G = np.full(g["generated"].shape, np.nan)
        G[g["gi"][:, 0], g["gi"][:, 1]] = vals
        return G

    def save(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(FIG / f"{name}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    def gmap(vals, name, title, label, cmap, vmin, vmax, extend="both", note=""):
        G = grid(vals)
        fig = plt.figure(figsize=(8.6, 4.9))
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.Robinson())
        ax.set_global()
        ax.add_feature(land50, facecolor="#cfcfcf", edgecolor="none", zorder=0)   # land without a generated series
        pm = ax.pcolormesh(lon_e, lat_e, np.ma.masked_invalid(G), cmap=cmap, vmin=vmin, vmax=vmax,
                           transform=ccrs.PlateCarree(), shading="flat", rasterized=True, zorder=1)
        ax.add_feature(coast50, facecolor="none", edgecolor="0.25", linewidth=0.3, zorder=2)
        ax.add_feature(bord50, facecolor="none", edgecolor="0.45", linewidth=0.2, zorder=2)
        cb = fig.colorbar(pm, ax=ax, orientation="horizontal", shrink=0.6, pad=0.04, extend=extend)
        cb.set_label(label)
        nv = int(np.isfinite(vals).sum())
        ax.set_title(title)
        fig.text(0.5, 0.02, f"1° grid, {nv:,} generated land cells coloured; grey = land without a generated series; "
                            f"white = ocean (no data). {note}", ha="center", fontsize=7)
        save(fig, name)

    f, m, wf, wm = F["file"], F["mc"], W["file"], W["mc"]
    q = lambda a, lo, hi: (float(np.nanpercentile(np.concatenate([f[a], m[a]]), lo)), float(np.nanpercentile(np.concatenate([f[a], m[a]]), hi)))
    lo, hi = q("std1", 1, 99)
    gmap(f.std1, "map_std_file", "(a) Temporal standard deviation — Noise_1deg_Hector_direct.nc", "Standard deviation [mm]", "viridis", lo, hi)
    gmap(m.std1, "map_std_mc_null", "(b) Same statistic, Monte Carlo of the configured recipe (null, same cells)", "Standard deviation [mm]", "viridis", lo, hi,
         note="Synthetic reference, not data.")
    lo2, hi2 = q("var1", 1, 99)
    gmap(f.var1, "map_variance_file", "Temporal variance — Noise_1deg_Hector_direct.nc", r"Variance [mm$^2$]", "viridis", lo2, hi2)
    gmap(f["mean"], "map_mean_file", "Temporal mean — Noise_1deg_Hector_direct.nc", "Temporal mean [mm]", "RdBu_r",
         -float(np.nanpercentile(np.abs(f["mean"]), 99)), float(np.nanpercentile(np.abs(f["mean"]), 99)))
    lo3, hi3 = q("kappa_ls", 1, 99)
    gmap(f.kappa_ls, "map_kappa_ls_file", "Spectral index κ (Lomb–Scargle, 0.5–52 cpy, manuscript method)", "κ  (P ∝ f$^{κ}$)",
         "magma", lo3, hi3)
    k = np.concatenate([wf.w_kappa, wm.w_kappa])
    gmap(wf.w_kappa, "map_kappa_whittle_file", "Power-law index κ = −2d (Whittle white + power-law fit)", "κ of the power-law component",
         "magma", float(np.nanpercentile(k, 1)), float(np.nanpercentile(k, 99)))
    ph = np.concatenate([wf.w_phi_w_drive, wm.w_phi_w_drive])
    gmap(wf.w_phi_w_drive, "map_white_fraction_drive_whittle_file", "White fraction of the driving variance (Whittle; Hector φ$_w$ convention)",
         "φ$_w$ estimate  [–]", "cividis", float(np.nanpercentile(ph, 1)), float(np.nanpercentile(ph, 99)))
    sh = np.concatenate([wf.w_white_share_sample_var, wm.w_white_share_sample_var])
    gmap(wf.w_white_share_sample_var, "map_white_share_of_sample_variance_file",
         "White-noise share of the realised sample variance (Whittle σ$_w^2$ / sample variance)", "White share [–]", "cividis",
         float(np.nanpercentile(sh, 1)), float(np.nanpercentile(sh, 99)))
    gmap(wf.w_pl_share_sample_var, "map_powerlaw_share_of_sample_variance_file",
         "Power-law share of the realised sample variance (1 − white share)", "Power-law share [–]", "cividis",
         1 - float(np.nanpercentile(sh, 99)), 1 - float(np.nanpercentile(sh, 1)))
    gmap(f.acf1, "map_acf1_file", "Lag-1 autocorrelation", "r(1) [–]", "plasma", *q("acf1", 1, 99))
    gmap(f.n_valid, "map_n_valid_file", "Number of valid daily values per cell", "Valid days", "Greys", 0, N, extend="neither")
    # ---------------- diagnostics
    def hist2(col, name, xlabel, a=f, b=m, bins=80, title=""):
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        lo_, hi_ = np.nanpercentile(np.concatenate([a[col], b[col]]), [0.1, 99.9])
        ax.hist(a[col], bins=bins, range=(lo_, hi_), density=True, histtype="stepfilled", alpha=0.55, color="#2a6f97", label=f"file (n={a[col].notna().sum():,})")
        ax.hist(b[col], bins=bins, range=(lo_, hi_), density=True, histtype="step", lw=1.4, color="#c1121f", label="MC of configured recipe (null)")
        ax.set_xlabel(xlabel); ax.set_ylabel("Density"); ax.legend(frameon=False, fontsize=7); ax.set_title(title)
        save(fig, name)
    hist2("std1", "hist_std", "Temporal standard deviation [mm]", title="Cell-wise standard deviation")
    hist2("mean", "hist_mean", "Temporal mean [mm]", title="Cell-wise temporal mean")
    hist2("kappa_ls", "hist_kappa_ls", "κ (Lomb–Scargle, 0.5–52 cpy)", title="Periodogram spectral index")
    hist2("acf1", "hist_acf1", "Lag-1 autocorrelation", title="Lag-1 autocorrelation")
    hist2("exkurt", "hist_exkurt", "Excess kurtosis", title="Excess kurtosis")
    hist2("w_kappa", "hist_whittle_kappa", "κ = −2d (Whittle)", a=wf, b=wm, title="Whittle power-law index")
    hist2("w_phi_w_drive", "hist_whittle_phi_w", "φ_w (driving-variance convention)", a=wf, b=wm, title="Whittle white fraction (driving)")
    hist2("w_white_share_sample_var", "hist_whittle_white_share", "White share of sample variance", a=wf, b=wm, title="White share of realised variance")
    # ensemble variance profile and autocovariance
    ef, em = np.load(CACHE / "ensemble_file.npz"), np.load(CACHE / "ensemble_mc.npz")
    th = json.loads((TAB / "theory_and_moment_fit.json").read_text())
    sw2, sd2 = p["sig_d"] ** 2 * p["phi_w"], p["sig_d"] ** 2 * p["phi_pl"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    t = np.arange(N) / 365.25 + 2000
    sm = lambda x: np.convolve(x, np.ones(31) / 31, mode="same") / np.convolve(np.ones_like(x), np.ones(31) / 31, mode="same")
    ax[0].plot(t, sm(ef["ens_s2"] / ef["ens_n"]), color="#2a6f97", lw=1.2, label="file: E[x$_t^2$] across cells (31-d running mean)")
    ax[0].plot(t, sm(em["ens_s2"] / em["ens_n"]), color="#c1121f", lw=1.0, ls="--", label=f"MC null, T0 = {th['T0_best_free_scales']} d")
    for T0, ls in ((0, ":"), (100000, "-.")):
        h2 = np.cumsum(pl_h(p["d"], T0 + N) ** 2)[T0:T0 + N]
        ax[0].plot(t, sw2 + sd2 * h2, color="0.3", lw=0.9, ls=ls, label=f"recipe expectation, T0 = {T0} d")
    ax[0].set_ylabel(r"mm$^2$"); ax[0].set_title("(a) Ensemble variance vs time"); ax[0].legend(frameon=False, fontsize=6.5)
    A = np.load(CACHE / "ensemble_acov_model.npz")
    lg = A["lags"]
    ax[1].semilogx(lg[1:], A["observed"][1:], color="#2a6f97", lw=1.4, label="file, mean sample autocovariance")
    ax[1].semilogx(lg[1:], A["input"][1:], color="0.2", ls="--", lw=1.0, label="recipe expectation (input parameters)")
    ax[1].semilogx(lg[1:], A["fitted"][1:], color="#c1121f", ls=":", lw=1.3, label="moment fit")
    ax[1].set_xlabel("Lag [days]"); ax[1].set_ylabel(r"mm$^2$"); ax[1].set_title("(b) Ensemble autocovariance"); ax[1].legend(frameon=False, fontsize=6.5)
    save(fig, "ensemble_variance_and_autocovariance")
    # mean PSD vs theoretical
    fcp = ef["f_cpy"]
    S_th = hector_psd(fcp, sw2, sd2, p["d"])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].loglog(fcp, ef["psd_sum"] / ef["ens_n"], color="#2a6f97", lw=0.8, label="file, mean periodogram")
    ax[0].loglog(fcp, em["psd_sum"] / em["ens_n"], color="#c1121f", lw=0.6, alpha=0.8, label="MC null, mean periodogram")
    ax[0].loglog(fcp, S_th, color="k", ls="--", lw=1, label="Hector-type theoretical PSD (input parameters, stationary)")
    ax[0].loglog(fcp, 2 * DT_YR * sw2 * np.ones_like(fcp), color="0.5", ls=":", lw=0.8, label="white floor 2Δt σ$_w^2$")
    ax[0].set_xlabel("Frequency [cycles/yr]"); ax[0].set_ylabel(r"PSD [mm$^2$/cpy]"); ax[0].legend(frameon=False, fontsize=6.5)
    ax[0].set_title("(a) Ensemble-mean power spectral density")
    ax[1].semilogx(fcp, (ef["psd_sum"] / ef["ens_n"]) / S_th, color="#2a6f97", lw=0.6, label="file")
    ax[1].semilogx(fcp, (em["psd_sum"] / em["ens_n"]) / S_th, color="#c1121f", lw=0.6, alpha=0.8, label="MC null")
    ax[1].axhline(1, color="k", lw=0.8)
    ax[1].set_xlabel("Frequency [cycles/yr]"); ax[1].set_ylabel("mean periodogram / theoretical PSD"); ax[1].legend(frameon=False, fontsize=7)
    ax[1].set_ylim(0.5, 1.5); ax[1].set_title("(b) Ratio to the theoretical spectrum")
    save(fig, "psd_ensemble_vs_theory")
    # correlation vs distance
    R = np.load(CACHE / "pair_correlations.npz")
    bins = np.array([0, 150, 300, 600, 1200, 2500, 5000, 10000, 20100])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for tag, col in (("file", "#2a6f97"), ("mc", "#c1121f")):
        rs = np.concatenate([R[k] for k in R.files if k.startswith(tag + "_") and not k.endswith("_dist")])
        ds_ = np.concatenate([R[k + "_dist"] for k in R.files if k.startswith(tag + "_") and not k.endswith("_dist")])
        b = np.digitize(ds_, bins) - 1
        mu = [rs[b == i].mean() for i in range(len(bins) - 1)]
        sd = [rs[b == i].std() for i in range(len(bins) - 1)]
        x = 0.5 * (bins[1:] + bins[:-1]) * (1.02 if tag == "mc" else 1)
        ax[0].errorbar(x, mu, yerr=sd, fmt="o-", ms=3, lw=1, capsize=2, color=col, label=f"{'file' if tag == 'file' else 'MC null'} (mean ± 1 sd)")
        ax[1].hist(R[f"{tag}_zonal_1"], bins=80, range=(-0.4, 0.4), density=True, histtype="step", lw=1.3, color=col,
                   label=f"{'file' if tag == 'file' else 'MC null'}: zonal neighbours")
    ax[0].axhline(0, color="k", lw=0.6); ax[0].set_xscale("log"); ax[0].set_xlabel("Separation [km]"); ax[0].set_ylabel("Correlation r")
    ax[0].set_title("(a) Correlation vs distance"); ax[0].legend(frameon=False, fontsize=7)
    ax[1].set_xlabel("Correlation r"); ax[1].set_ylabel("Density"); ax[1].set_title("(b) Neighbouring-cell correlations"); ax[1].legend(frameon=False, fontsize=7)
    save(fig, "spatial_correlation")
    # common mode
    cf, cmc = np.load(CACHE / "common_mode_file.npy"), np.load(CACHE / "common_mode_mc.npy")
    fig, ax = plt.subplots(figsize=(10, 2.8))
    ax.plot(t, cf[0], color="#2a6f97", lw=0.5, label="file: equal-weight spatial mean")
    ax.plot(t, cmc[0], color="#c1121f", lw=0.5, alpha=0.7, label="MC null: equal-weight spatial mean")
    ax.set_ylabel("mm"); ax.legend(frameon=False, fontsize=7); ax.set_title("Spatial mean of the noise through time (common-mode check)")
    save(fig, "common_mode")
    # std vs latitude and land fraction
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for d_, col, lab in ((f, "#2a6f97", "file"), (m, "#c1121f", "MC null")):
        lb = np.arange(-90, 91, 5)
        b = np.digitize(d_.lat, lb) - 1
        ax[0].plot(0.5 * (lb[1:] + lb[:-1]), [d_.std1[b == i].median() if (b == i).any() else np.nan for i in range(len(lb) - 1)], "o-", ms=3, color=col, label=lab)
        fb = [(-0.01, 0.01), (0.01, 0.5), (0.5, 0.99), (0.99, 1.01)]
        ax[1].plot(range(4), [d_.std1[(d_.landfrac > a) & (d_.landfrac <= c)].median() for a, c in fb], "o-", color=col, label=lab)
    ax[0].set_xlabel("Latitude [°]"); ax[0].set_ylabel("Median std [mm]"); ax[0].legend(frameon=False, fontsize=7); ax[0].set_title("(a) Std by 5° latitude band")
    ax[1].set_xticks(range(4)); ax[1].set_xticklabels(["f=0", "0<f≤0.5", "0.5<f<1", "f=1"]); ax[1].set_xlabel("1° land fraction f (0.5° GLOBE mask)")
    ax[1].set_ylabel("Median std [mm]"); ax[1].legend(frameon=False, fontsize=7); ax[1].set_title("(b) Std by land fraction")
    save(fig, "std_by_latitude_and_landfraction")
    # example series
    rng = np.random.default_rng(SEED + 9)
    Xf = load_series("file")
    ks = np.sort(rng.choice(len(Xf), 3, replace=False))
    fig, ax = plt.subplots(3, 1, figsize=(10, 5), sharex=True)
    for a_, k in zip(ax, ks):
        a_.plot(t, Xf[k], lw=0.3, color="#2a6f97")
        a_.set_ylabel("mm"); a_.set_title(f"cell lat {g['lat_c'][k]:.1f}°, lon {g['lon_c'][k]:.1f}°", fontsize=8)
    save(fig, "example_series_file")
    if (TAB / "reml_fits.csv").exists():
        r = pd.read_csv(TAB / "reml_fits.csv")
        fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
        for a_, col, lab in zip(ax, ("kappa", "p_drive", "white_fraction_8401"), ("κ (REML)", "p_drive (REML; Hector φ_w convention)", "white fraction, 8401-d record (REML)")):
            for src, c_ in (("file", "#2a6f97"), ("mc", "#c1121f")):
                v_ = r.loc[r.source == src, col].dropna()
                a_.hist(v_, bins=30, density=True, histtype="step", lw=1.3, color=c_, label=f"{src} (n={len(v_)})")
            a_.set_xlabel(lab); a_.legend(frameon=False, fontsize=7)
        save(fig, "reml_subset")
    log("figures written")


# ============================================================================= main
def environment():
    import scipy, matplotlib, netCDF4
    try:
        import cartopy; cv = cartopy.__version__
    except Exception:
        cv = None
    env = dict(python=sys.version, platform=platform.platform(), numpy=np.__version__, pandas=pd.__version__,
               scipy=scipy.__version__, matplotlib=matplotlib.__version__, netCDF4=netCDF4.__version__, cartopy=cv,
               seed=SEED, ls_bands=LS_BANDS, fft_bands=FFT_BANDS, acf_lags=ACF_LAGS, script=str(Path(__file__).resolve()))
    (OUT / "environment.json").write_text(json.dumps(env, indent=2))


STAGES = dict(scan=scan, stats=stats, theory=theory, mc=mc, spatial=spatial, whittle=whittle, reml=reml, context=context,
              tables=tables, figures=figures)

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for d in (CACHE, TAB, FIG):
        d.mkdir(exist_ok=True)
    environment()
    todo = sys.argv[1:] or ["all"]
    if todo == ["all"]:
        todo = list(STAGES)
    for s in todo:
        log(f"=== stage {s}")
        t0 = time.time()
        STAGES[s]()
        log(f"=== stage {s} done in {time.time() - t0:.0f} s")

r"""
run_real_gnss_separation_2models.py   (now 3 models; file name kept because other scripts import it)

Applies three PatchFormers to the REAL GNSS stations and compares them.

  4src          : best_patchformer_land10000_4src_hector.pt -> NTAL, NTOL, HYDL, Noise   (trained on gridded cells)
  3src          : best_patchformer_land10000_3src.pt        -> NTAL, NTOL, HYDL; Residual = input - sum (gridded)
  residual_real : best_patchformer_stations_win2048_p32_d128x4.pt -> NTAL, NTOL, HYDL, Residual
                  (trained on the REAL stations, gnss_stations_patchformer_4src.ipynb; its train/val stations
                   were seen in training -> judge it on the TEST stations, which include the 134 focus stations)

Gridded models: trained on complete 8401-day series, input (x - mean) / std(x); here each station is
normalised the same way over its OBSERVED days, gap days filled with the station mean.
residual_real: exactly as in its notebook -- 2048-day windows, input [signal, mask], per-window
normalisation over observed days, overlapping windows (stride 512) blended with a Hann taper.
Predictions on gap days are discarded for all models.

Inputs
  G:\Focus_Meeting\patchformer_dataset.npz          gnss_up (= NGL_Cleaned_Data detrend_up_mm),
                                                    ESMGFZ ntal/ntol/hydl/residuals, mask, lat/lon, split,
                                                    is_focus (134 stations)
  G:\ESMGFZ\NGL_Cleaned_Data_SignalSeparated\<STA>_source_separation.csv
                                                    ERA5 / GLDAS2 / MERRA2 HYDL-Up columns (EOST)
Outputs (G:\Focus_Meeting\PatchFormer_Real_GNSS)
  separated\<model>\<STA>.csv                       separated series per station (observed days)
  stats\<model>_comparison_stats.csv                per-station corr / RMS / relative RMSE (+ split)
  stats\summary_medians.csv                         medians for all / train / val / test / focus134
  maps\<model>\map_corr_rms_vs_<REF>.png            same layout as the earlier ERA5 map
  maps\residual_real_test_only\...                  residual_real on its test stations only
  maps\comparison\..._all_models.png                all models stacked, all stations
  maps\comparison_test_only\..._all_models.png      all models stacked, test stations only (fair)
  timeseries_134\<STA>.png                          all models' outputs for the 134 focus stations

Statistics: over days where both series exist (>= 30), both de-meaned over those days (the models
predict zero-mean components, so offsets are not part of the error).
    corr = Pearson r,  RMS = rms(pred - ref) [mm],  relative RMSE = RMS / std(ref)
"""
import os
import warnings
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # Windows OMP fix (torch MKL vs matplotlib)

from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# =============================================================================
# CONFIG
# =============================================================================
NPZ     = Path(r"G:\Focus_Meeting\patchformer_dataset.npz")
REF_DIR = Path(r"G:\ESMGFZ\NGL_Cleaned_Data_SignalSeparated")
OUT     = Path(r"G:\Focus_Meeting\PatchFormer_Real_GNSS")
DL      = Path(r"C:\Users\Majid\Downloads")

MODELS = {
    "4src": dict(kind="grid", ckpt=DL / "best_patchformer_land10000_4src_hector.pt", n_src=4, last="Noise",
                 color="crimson", label="PatchFormer 4src (gridded, Noise predicted)"),
    "3src": dict(kind="grid", ckpt=DL / "best_patchformer_land10000_3src.pt", n_src=3, last="Residual",
                 color="royalblue", label="PatchFormer 3src (gridded, Residual = input - sum)"),
    "residual_real": dict(kind="station", ckpt=DL / "best_patchformer_stations_win2048_p32_d128x4.pt", n_src=4,
                          last="Residual", color="forestgreen",
                          label="PatchFormer residual_real (trained on real stations)"),
}
MODEL_COLORS = {k: v["color"] for k, v in MODELS.items()}
ARCH = dict(patch=32, d_model=128, n_heads=4, n_layers=4, d_ff=256, dropout=0.1)          # gridded models
ST_ARCH = dict(patch=32, d_model=128, n_heads=8, n_layers=4, d_ff=512, dropout=0.1)       # residual_real (notebook CFG)
ST_WIN, ST_STRIDE, ST_MIN_OBS = 2048, 512, 64
COMP = ["NTAL", "NTOL", "HYDL", "Noise"]          # 4th channel = Noise / Residual
EOST = [("ERA5", "ERA5_HYDL_up_mm"), ("GLDAS2", "GLDAS2_HYDL_up_mm"), ("MERRA2", "MERRA2_HYDL_up_mm")]
MIN_OVERLAP_N = 30
BATCH = 32
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# =============================================================================
# MODELS -- identical to the training notebooks
# =============================================================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=4096):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, h):
        return h + self.pe[:, :h.shape[1]]


class PatchFormer(nn.Module):
    """Gridded notebooks (gnss_1d_patchformer_land_only_{4src_noise,3src}_report.ipynb)."""
    def __init__(self, n_src, patch, d_model, n_heads, n_layers, d_ff, dropout):
        super().__init__()
        self.patch, self.n_src = patch, n_src
        self.embed = nn.Conv1d(1, d_model, kernel_size=patch, stride=patch)
        self.pos = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.unembed = nn.Linear(d_model, patch * n_src)

    def forward(self, x):                                  # (B, 1, L) -> (B, n_src, L)
        L = x.shape[-1]
        x = F.pad(x, (0, (-L) % self.patch), mode="reflect")
        h = self.encoder(self.pos(self.embed(x).transpose(1, 2)))
        y = self.unembed(h)
        B, P, _ = y.shape
        y = y.view(B, P, self.patch, self.n_src).permute(0, 3, 1, 2).reshape(B, self.n_src, P * self.patch)
        return y[..., :L]


class StationPatchFormer(nn.Module):
    """Station notebook (gnss_stations_patchformer_4src.ipynb): [signal, mask] input, pre-LN, refine head."""
    def __init__(self, patch, d_model, n_heads, n_layers, d_ff, dropout, n_src=4):
        super().__init__()
        self.patch, self.n_src = patch, n_src
        self.embed = nn.Conv1d(2, d_model, kernel_size=patch, stride=patch)
        self.pos = PositionalEncoding(d_model)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False)
        self.unembed = nn.Linear(d_model, patch * n_src)
        self.refine = nn.Sequential(nn.Conv1d(n_src + 2, 32, 9, padding=4), nn.GELU(),
                                    nn.Conv1d(32, n_src, 9, padding=4))

    def forward(self, x, m):                               # x: (B, 2, L), m: (B, L) -> (B, 4, L)
        B, _, L = x.shape
        empty = m.view(B, L // self.patch, self.patch).sum(-1) == 0
        h = self.drop(self.pos(self.embed(x).transpose(1, 2)))
        h = self.encoder(h, src_key_padding_mask=empty)
        y = self.unembed(h)
        P = y.shape[1]
        y = y.view(B, P, self.patch, self.n_src).permute(0, 3, 1, 2).reshape(B, self.n_src, L)
        return y + self.refine(torch.cat([y, x], 1))


def load_model(spec):
    sd = torch.load(spec["ckpt"], map_location=DEV, weights_only=False)
    sd = sd.get("model", sd)                              # plain state_dict or {'model', 'cfg'}
    model = (PatchFormer(spec["n_src"], **ARCH) if spec["kind"] == "grid" else StationPatchFormer(**ST_ARCH)).to(DEV)
    model.load_state_dict(sd)                             # strict: architecture must match exactly
    return model.eval()


# =============================================================================
# DATA
# =============================================================================
def load_data():
    z = np.load(NPZ)
    D = {k: z[k] for k in ("data", "mask", "stations", "lat", "lon", "is_focus", "split", "dates")}
    D["time"] = pd.to_datetime(D["dates"])
    print(f"[data] {len(D['stations'])} stations x {len(D['time'])} days")
    return D


def load_eost_refs(D):
    # (S, 3, T) ERA5/GLDAS2/MERRA2 HYDL-Up in mm (NaN where missing); cached after the first run.
    cache = OUT / "eost_hydl_refs_cache.npz"
    if cache.exists():
        c = np.load(cache)
        if np.array_equal(c["stations"], D["stations"]):
            print(f"[refs] loaded cache {cache.name}")
            return c["refs"]
    S, T = D["mask"].shape
    refs = np.full((S, len(EOST), T), np.nan, np.float32)
    pos = pd.Series(np.arange(T), index=D["time"])
    missing = 0
    for i, sta in enumerate(D["stations"]):
        f = REF_DIR / f"{sta}_source_separation.csv"
        if not f.exists():
            missing += 1; continue
        df = pd.read_csv(f, usecols=["date"] + [c for _, c in EOST], parse_dates=["date"])
        idx = pos.reindex(df["date"]).values
        ok = ~np.isnan(idx)
        refs[i][:, idx[ok].astype(int)] = df.loc[ok, [c for _, c in EOST]].values.T
        if i % 1000 == 0:
            print(f"  [refs] {i}/{S}")
    print(f"[refs] EOST references read for {S - missing}/{S} stations")
    np.savez_compressed(cache, refs=refs, stations=D["stations"])
    return refs


# =============================================================================
# INFERENCE
# =============================================================================
@torch.no_grad()
def separate_grid(model, n_src, D):
    # Full-series inference. Returns P (S, 4, T) mm, NaN on gap days; channel 3 = Noise or input - sum.
    x_all, m_all = D["data"][..., 0], D["mask"]
    S, T = m_all.shape
    P = np.full((S, 4, T), np.nan, np.float32)
    for i in range(0, S, BATCH):
        x = np.nan_to_num(x_all[i:i + BATCH]).astype(np.float64)
        m = m_all[i:i + BATCH]
        n = m.sum(1, keepdims=True)
        mu = (x * m).sum(1, keepdims=True) / n
        xc = np.where(m, x - mu, 0.0)                     # gap days = station mean
        sd = np.sqrt((xc ** 2).sum(1, keepdims=True) / n) + 1e-6
        xn = torch.tensor((xc / sd)[:, None], dtype=torch.float32, device=DEV)
        pred = model(xn).cpu().numpy() * sd[:, None]      # (B, n_src, T) mm
        if n_src == 3:
            pred = np.concatenate([pred, (xc - pred.sum(1))[:, None]], 1)
        pred[~np.broadcast_to(m[:, None], pred.shape)] = np.nan
        P[i:i + BATCH] = pred
    return P


@torch.no_grad()
def separate_station(model, D, bs=128):
    # Windowed inference exactly as in the station notebook's predict_series().
    x_all, m_all = np.nan_to_num(D["data"][..., 0]), D["mask"]
    S, T = m_all.shape
    L = ST_WIN
    starts = np.unique(np.r_[np.arange(0, T - L + 1, ST_STRIDE), T - L])
    cum = np.concatenate([np.zeros((S, 1), np.int64), m_all.cumsum(1)], 1)
    row, t_all = np.repeat(np.arange(S), len(starts)), np.tile(starts, S)
    keep = cum[row, t_all + L] - cum[row, t_all] >= ST_MIN_OBS
    row, t_all = row[keep], t_all[keep]
    taper = (np.hanning(L) * 0.999 + 0.001).astype(np.float32)
    acc = np.zeros((S, 4, T), np.float32)
    wsum = np.zeros((S, T), np.float32)
    for i in range(0, len(row), bs):
        r, t0 = row[i:i + bs], t_all[i:i + bs]
        idx = t0[:, None] + np.arange(L)
        x = torch.from_numpy(x_all[r[:, None], idx].astype(np.float32))
        m = torch.from_numpy(m_all[r[:, None], idx].astype(np.float32))
        n = m.sum(1, keepdim=True).clamp_min(1.0)
        mu = (x * m).sum(1, keepdim=True) / n
        xc = (x - mu) * m
        sd = torch.sqrt((xc ** 2).sum(1, keepdim=True) / n).clamp_min(0.1)
        xin = torch.stack([xc / sd, m], 1).to(DEV)
        pred = model(xin, m.to(DEV)).cpu() * sd[..., None]                    # (B, 4, L) mm
        pred = pred - (pred * m[:, None]).sum(2, keepdim=True) / n[..., None]
        wt = torch.from_numpy(taper)[None] * m
        p, w = (pred * wt[:, None]).numpy(), wt.numpy()
        for b in range(len(r)):
            acc[r[b], :, t0[b]:t0[b] + L] += p[b]
            wsum[r[b], t0[b]:t0[b] + L] += w[b]
        if (i // bs) % 100 == 0:
            print(f"  [residual_real] window {i}/{len(row)}")
    with np.errstate(invalid="ignore", divide="ignore"):
        P = acc / wsum[:, None]
    P[np.broadcast_to(((wsum == 0) | ~m_all)[:, None], P.shape)] = np.nan
    return P


def separate(spec, D):
    model = load_model(spec)
    return separate_grid(model, spec["n_src"], D) if spec["kind"] == "grid" else separate_station(model, D)


def write_station_csvs(name, P, D):
    d = OUT / "separated" / name; d.mkdir(parents=True, exist_ok=True)
    dates = D["time"].strftime("%Y-%m-%d").values
    for i, sta in enumerate(D["stations"]):
        m = D["mask"][i]
        df = pd.DataFrame({"date": dates[m], "gnss_up": D["data"][i, m, 0]})
        for j, c in enumerate(COMP[:3] + [MODELS[name]["last"]]):
            df[c] = P[i, j, m]
        df.round(4).to_csv(d / f"{sta}.csv", index=False)
    print(f"[csv] {len(D['stations'])} files -> {d}")


def read_separated(name, D):
    # Re-load a model's separated CSVs into P (S, 4, T) (used when the inference is skipped).
    S, T = D["mask"].shape
    P = np.full((S, 4, T), np.nan, np.float32)
    pos = pd.Series(np.arange(T), index=D["time"].strftime("%Y-%m-%d"))
    cols = COMP[:3] + [MODELS[name]["last"]]
    for i, sta in enumerate(D["stations"]):
        df = pd.read_csv(OUT / "separated" / name / f"{sta}.csv")
        P[i][:, pos[df["date"]].values] = df[cols].values.T
    return P


# =============================================================================
# STATISTICS
# =============================================================================
def stats_vs(pred, ref):
    # Per-station n, corr, rms, rel_rmse over common days, both de-meaned. pred/ref: (S, T).
    ok = np.isfinite(pred) & np.isfinite(ref)
    n = ok.sum(1)
    p = np.where(ok, pred, np.nan); r = np.where(ok, ref, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN rows -> NaN
        p = p - np.nanmean(p, 1, keepdims=True); r = r - np.nanmean(r, 1, keepdims=True)
        sp, sr = np.sqrt(np.nanmean(p ** 2, 1)), np.sqrt(np.nanmean(r ** 2, 1))
        corr = np.nanmean(p * r, 1) / (sp * sr)
        rms = np.sqrt(np.nanmean((p - r) ** 2, 1))
        rel = rms / sr
    bad = (n < MIN_OVERLAP_N) | (sp == 0) | (sr == 0)
    for a in (corr, rms, rel):
        a[bad] = np.nan
    return n, corr, rms, rel


def esmgfz_refs(D):
    # (S, 4, T) ESMGFZ ntal, ntol, hydl, residual (input - sum) in mm, NaN on gap days
    esm = np.ascontiguousarray(D["data"][..., 1:].transpose(0, 2, 1))
    esm[~np.broadcast_to(D["mask"][:, None], esm.shape)] = np.nan
    return esm


def comparisons(P, esm, eost):
    # (label, component, reference name, pred (S,T), ref (S,T))
    out = [("HYDL", "HYDL", ref, P[:, 2], eost[:, k]) for k, (ref, _) in enumerate(EOST)]
    out.append(("HYDL", "HYDL", "ESMGFZ", P[:, 2], esm[:, 2]))
    out.append(("NTAL", "NTAL", "ESMGFZ", P[:, 0], esm[:, 0]))
    out.append(("NTOL", "NTOL", "ESMGFZ", P[:, 1], esm[:, 1]))
    out.append(("Noise", "Noise/Residual", "ESMGFZ", P[:, 3], esm[:, 3]))
    return out


def compute_stats(name, P, D, esm, eost):
    tab = pd.DataFrame({"station": D["stations"], "lat": D["lat"], "lon": D["lon"],
                        "split": D["split"], "focus134": D["is_focus"]})
    for comp, _, ref, pred, r in comparisons(P, esm, eost):
        n, corr, rms, rel = stats_vs(pred, r)
        key = f"{comp}_vs_{ref}"
        tab[f"{key}_n"], tab[f"{key}_corr"], tab[f"{key}_rms_mm"], tab[f"{key}_rel_rmse"] = n, corr, rms, rel
    d = OUT / "stats"; d.mkdir(parents=True, exist_ok=True)
    tab.to_csv(d / f"{name}_comparison_stats.csv", index=False)
    return tab


# =============================================================================
# MAPS
# =============================================================================
def _map_ax(ax):
    ax.add_feature(cfeature.LAND, facecolor="0.92")
    ax.add_feature(cfeature.COASTLINE, linewidth=0.4)
    ax.add_feature(cfeature.BORDERS, linewidth=0.2, edgecolor="0.6")
    ax.set_global()


def _panel(fig, ax, tab, col, cmap, vmin, vmax, cblabel, title):
    _map_ax(ax)
    v = tab[col].notna()
    sc = ax.scatter(tab.loc[v, "lon"], tab.loc[v, "lat"], c=tab.loc[v, col], cmap=cmap, vmin=vmin, vmax=vmax,
                    s=10, transform=ccrs.PlateCarree(), edgecolors="none")
    cb = fig.colorbar(sc, ax=ax, orientation="horizontal", pad=0.05, shrink=0.7, extend="max" if vmin == 0 else "neither")
    cb.set_label(cblabel)
    ax.set_title(f"{title}  (n={int(v.sum())} stations)")


def _row(fig, axes, tab, key, what, vmax_rms, vmax_rel, prefix=""):
    _panel(fig, axes[0], tab, f"{key}_corr", "RdYlBu_r", -1, 1, "Pearson correlation", f"{prefix}{what}: correlation")
    _panel(fig, axes[1], tab, f"{key}_rms_mm", "viridis", 0, vmax_rms, "RMS (mm)", f"{prefix}{what}: RMS")
    _panel(fig, axes[2], tab, f"{key}_rel_rmse", "magma_r", 0, vmax_rel,
           "Relative RMSE (RMS / std_ref, unitless)", f"{prefix}{what}: relative RMSE")


def map_name(comp, ref):
    return f"map_corr_rms_vs_{ref}.png" if comp == "HYDL" else f"map_{comp}_corr_rms_vs_{ref}.png"


def _single_map(tab, key, what, title, path):
    fig, axes = plt.subplots(1, 3, figsize=(28, 7), subplot_kw={"projection": ccrs.Robinson()})
    _row(fig, axes, tab, key, what, np.nanpercentile(tab[f"{key}_rms_mm"], 95),
         np.nanpercentile(tab[f"{key}_rel_rmse"], 95))
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def _stacked_map(tabs, key, what, title, path):
    both = pd.concat(tabs.values())
    vr, vl = np.nanpercentile(both[f"{key}_rms_mm"], 95), np.nanpercentile(both[f"{key}_rel_rmse"], 95)
    fig, axes = plt.subplots(len(tabs), 3, figsize=(28, 7 * len(tabs)), subplot_kw={"projection": ccrs.Robinson()})
    for r, (name, tab) in enumerate(tabs.items()):
        _row(fig, axes[r], tab, key, what, vr, vl, prefix=f"[{name}] ")
    fig.suptitle(title, fontsize=15)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight"); plt.close(fig)


def plot_maps(tabs, P_any, esm, eost):
    order = " / ".join(tabs)
    for comp, comp_label, ref, _, _ in comparisons(P_any, esm, eost):
        key = f"{comp}_vs_{ref}"
        what = f"Model {comp_label} vs {ref}"
        fname = map_name(comp, ref)
        for name, tab in tabs.items():         # one figure per model, same layout as the earlier ERA5 map
            _single_map(tab, key, what, f"{MODELS[name]['label']}: predicted {comp_label} vs {ref} loading -- Up component",
                        OUT / "maps" / name / fname)
        rr = tabs["residual_real"]
        _single_map(rr[rr.split == "test"], key, what,
                    f"{MODELS['residual_real']['label']}: TEST stations only -- {comp_label} vs {ref}",
                    OUT / "maps" / "residual_real_test_only" / fname)
        _stacked_map(tabs, key, what, f"Predicted {comp_label} vs {ref} -- all stations ({order}, top to bottom)",
                     OUT / "maps" / "comparison" / fname.replace(".png", "_all_models.png"))
        _stacked_map({k: t[t.split == "test"] for k, t in tabs.items()}, key, what,
                     f"Predicted {comp_label} vs {ref} -- TEST stations only ({order}, top to bottom)",
                     OUT / "maps" / "comparison_test_only" / fname.replace(".png", "_all_models.png"))
        print(f"[map] {key}")


def summary_table(tabs):
    rows = []
    for name, tab in tabs.items():
        keys = sorted({c[:-5] for c in tab.columns if c.endswith("_corr")})
        subsets = [("all", tab), ("train", tab[tab.split == "train"]), ("val", tab[tab.split == "val"]),
                   ("test", tab[tab.split == "test"]), ("focus134", tab[tab.focus134])]
        for subset, t in subsets:
            for k in keys:
                rows.append(dict(model=name, subset=subset, comparison=k, n_stations=int(t[f"{k}_corr"].notna().sum()),
                                 median_corr=t[f"{k}_corr"].median(), median_rms_mm=t[f"{k}_rms_mm"].median(),
                                 median_rel_rmse=t[f"{k}_rel_rmse"].median()))
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "stats" / "summary_medians.csv", index=False)
    return s


# =============================================================================
# TIME SERIES -- 134 focus stations
# =============================================================================
def plot_focus_timeseries(Ps, D, esm, eost):
    d = OUT / "timeseries_134"; d.mkdir(parents=True, exist_ok=True)
    t = D["time"]
    dm = lambda a: a - np.nanmean(a)
    ref_col = {"ERA5": "tab:cyan", "GLDAS2": "tab:orange", "MERRA2": "tab:purple"}
    for i in np.where(D["is_focus"])[0]:
        m = D["mask"][i]
        sta = D["stations"][i]
        ref4 = esm[i]                                                             # (4, T)
        x = np.where(m, D["data"][i, :, 0], np.nan)
        fig, axes = plt.subplots(5, 1, figsize=(16, 14), sharex=True)
        axes[0].plot(t, dm(x), "k", lw=0.5, label="GNSS up (input)")
        for name, P in Ps.items():
            axes[0].plot(t, dm(np.nansum(P[i, :3], 0) + np.where(m, 0, np.nan)), color=MODEL_COLORS[name], lw=0.5,
                         alpha=0.8, label=f"{name}: NTAL+NTOL+HYDL")
        axes[0].set_ylabel("GNSS up [mm]")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for j, c in enumerate(COMP):
                ax = axes[j + 1]
                ax.plot(t, dm(ref4[j]), "k", lw=0.6, label="ESMGFZ" if c != "Noise" else "ESMGFZ residual (input - sum)")
                if c == "HYDL":
                    for k, (ref, _) in enumerate(EOST):
                        ax.plot(t, dm(eost[i, k]), color=ref_col[ref], lw=0.5, alpha=0.7, label=ref)
                txt = []
                for name, P in Ps.items():
                    lab = name + (f" {MODELS[name]['last']}" if c == "Noise" else "")
                    ax.plot(t, dm(P[i, j]), color=MODEL_COLORS[name], lw=0.6, alpha=0.85, label=lab)
                    _, r, rms, _ = stats_vs(P[i, j][None], ref4[j][None])
                    txt.append(f"{name}: r={r[0]:.2f}, RMS={rms[0]:.1f} mm")
                ax.set_ylabel(f"{'Noise / Residual' if c == 'Noise' else c} [mm]")
                ax.set_title("vs ESMGFZ -- " + "   |   ".join(txt), loc="left", fontsize=9)
        for ax in axes:
            ax.grid(alpha=0.3); ax.legend(loc="upper right", fontsize=7, ncol=4)
        axes[-1].xaxis.set_major_locator(mdates.YearLocator(2))
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        axes[-1].set_xlim(t[0], t[-1])
        fig.suptitle(f"{sta}  ({D['lat'][i]:.2f}°, {D['lon'][i]:.2f}°)  -- PatchFormer separation, "
                     f"{' / '.join(Ps)} (all series de-meaned)", fontweight="bold")
        fig.tight_layout()
        fig.savefig(d / f"{sta}.png", dpi=110); plt.close(fig)
    print(f"[timeseries] {int(D['is_focus'].sum())} figures -> {d}")


# =============================================================================
def main(rerun=("residual_real",)):
    # Models listed in `rerun` are inferred; the others are re-loaded from their separated CSVs
    # (pass rerun=tuple(MODELS) to recompute everything).
    OUT.mkdir(parents=True, exist_ok=True)
    D = load_data()
    eost = load_eost_refs(D)
    esm = esmgfz_refs(D)
    Ps, tabs = {}, {}
    for name, spec in MODELS.items():
        if name in rerun or not (OUT / "separated" / name).exists():
            print(f"[model] {name}: {spec['ckpt'].name} on {DEV}")
            Ps[name] = separate(spec, D)
            write_station_csvs(name, Ps[name], D)
        else:
            print(f"[model] {name}: re-using separated CSVs")
            Ps[name] = read_separated(name, D)
        tabs[name] = compute_stats(name, Ps[name], D, esm, eost)
    s = summary_table(tabs)
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(s[s.subset.isin(["test", "focus134"])].pivot_table(
            index=["comparison", "subset"], columns="model", values=["median_corr", "median_rel_rmse"]).round(3))
    plot_maps(tabs, Ps["4src"], esm, eost)
    plot_focus_timeseries(Ps, D, esm, eost)
    print("done ->", OUT)


if __name__ == "__main__":
    main()

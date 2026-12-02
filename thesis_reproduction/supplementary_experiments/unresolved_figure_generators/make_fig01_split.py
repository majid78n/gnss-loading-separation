r"""
Split of Fig. 1 (dataset overview) into two separate 300-dpi figures.

  fig01a_loading_std.png   : temporal std (2000-2022) of daily vertical
                             displacement for (a) NTAL, (b) NTOL, (c) HYDL
  fig01b_gnss_stations.png : the 5,044 GNSS stations coloured by record length
                             (years with daily solutions within 2000-2022)

Inputs
  G:\ESMGFZ\DAILY_VERTICAL_1deg\{NTAL,NTOL,HYDL}_1deg.nc   (variable "up")
  G:\NGL_09\Common_with_EOST\*.tenv3                        (5,044 stations)

Colour scales capped at the 99th percentile of each field, Robinson projection,
as in the original combined figure.
"""
import glob
import os

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap

GRID_DIR = r"G:\ESMGFZ\DAILY_VERTICAL_1deg"
STA_DIR = r"G:\NGL_09\Common_with_EOST"
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(OUT_DIR, "fig01_split_cache.npz")
DPI = 300
T0, T1 = 2000.0, 2023.0          # decimal-year window 2000-01-01 .. 2022-12-31

PROJ = ccrs.Robinson()
PC = ccrs.PlateCarree()
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})


# ---------------------------------------------------------------- data
def grid_std(comp, chunk=500):
    """Temporal std of 'up' (mm) with a streaming two-pass-free accumulation."""
    ds = xr.open_dataset(os.path.join(GRID_DIR, f"{comp}_1deg.nc"))
    up = ds["up"]
    units = str(up.attrs.get("units", "")).lower()
    nt = up.sizes["time"]
    s = np.zeros(up.shape[1:], np.float64)
    ss = np.zeros_like(s)
    n = np.zeros_like(s)
    for i in range(0, nt, chunk):
        a = up.isel(time=slice(i, i + chunk)).values.astype(np.float64)
        ok = np.isfinite(a)
        a = np.where(ok, a, 0.0)
        # remove a provisional per-cell offset to keep sums well-conditioned
        if i == 0:
            ref = np.nanmean(np.where(ok, a, np.nan), axis=0)
            ref = np.nan_to_num(ref)
        a = np.where(ok, a - ref, 0.0)
        s += a.sum(0)
        ss += (a * a).sum(0)
        n += ok.sum(0)
    lat, lon = ds["lat"].values, ds["lon"].values
    ds.close()
    with np.errstate(invalid="ignore", divide="ignore"):
        var = (ss - s * s / n) / (n - 1)
    std = np.sqrt(np.clip(var, 0, None))
    std[n < 2] = np.nan
    scale = 1.0 if units in ("mm", "millimeter", "millimeters") else 1000.0
    if units == "" and np.nanmax(std) > 1.0:   # already mm
        scale = 1.0
    print(f"  {comp}: units='{units}', scale x{scale:g}, "
          f"max std {np.nanmax(std) * scale:.2f} mm")
    return lat, lon, std * scale


def station_record_lengths():
    files = sorted(glob.glob(os.path.join(STA_DIR, "*.tenv3")))
    lats, lons, years = [], [], []
    for fp in files:
        yrs = []
        la = lo = None
        with open(fp) as f:
            f.readline()
            for line in f:
                p = line.split()
                if len(p) < 21:
                    continue
                y = float(p[2])
                if la is None:
                    la, lo = float(p[-3]), float(p[-2])
                if T0 <= y < T1:
                    yrs.append(p[3])                  # MJD -> unique days
        if la is None:
            continue
        lats.append(la)
        lons.append(((lo + 180) % 360) - 180)
        years.append(len(set(yrs)) / 365.25)
    return np.array(lats), np.array(lons), np.array(years)


def load_all():
    if os.path.exists(CACHE):
        d = np.load(CACHE)
        return {k: d[k] for k in d.files}
    out = {}
    print("Computing loading std fields ...")
    for c in ("NTAL", "NTOL", "HYDL"):
        lat, lon, std = grid_std(c)
        out[c] = std
        out["lat"], out["lon"] = lat, lon
    print("Reading station record lengths ...")
    out["slat"], out["slon"], out["syears"] = station_record_lengths()
    np.savez_compressed(CACHE, **out)
    return out


# ---------------------------------------------------------------- plotting
def base_axes(ax, land=None):
    ax.set_global()
    if land:
        ax.add_feature(cfeature.LAND, facecolor=land, zorder=0)
    ax.coastlines(linewidth=0.4, color="0.15", zorder=3)
    ax.spines["geo"].set_linewidth(0.6)


def fig_loading(d):
    titles = [("NTAL", "(a) NTAL vertical displacement"),
              ("NTOL", "(b) NTOL vertical displacement"),
              ("HYDL", "(c) HYDL vertical displacement")]
    fig = plt.figure(figsize=(6.5, 9.6))
    lon, lat = d["lon"], d["lat"]
    # cell edges for pcolormesh
    dlon = np.diff(lon).mean()
    dlat = np.diff(lat).mean()
    lon_e = np.r_[lon - dlon / 2, lon[-1] + dlon / 2]
    lat_e = np.r_[lat - dlat / 2, lat[-1] + dlat / 2]
    for k, (c, t) in enumerate(titles):
        ax = fig.add_axes([0.03, 0.685 - k * 0.325, 0.80, 0.29], projection=PROJ)
        base_axes(ax)
        f = d[c]
        vmax = np.nanpercentile(f, 99)
        m = ax.pcolormesh(lon_e, lat_e, f, cmap="Blues", vmin=0, vmax=vmax,
                          transform=PC, shading="flat", rasterized=True, zorder=1)
        ax.set_title(t, loc="left", fontsize=10.5, pad=4)
        pos = ax.get_position()
        cax = fig.add_axes([0.855, pos.y0 + 0.03, 0.022, pos.height - 0.06])
        cb = fig.colorbar(m, cax=cax, extend="max")
        cb.set_label("Standard deviation (mm)")
        cb.outline.set_linewidth(0.5)
    out = os.path.join(OUT_DIR, "fig01a_loading_std.png")
    fig.savefig(out, dpi=DPI, bbox_inches="tight", pad_inches=0.05,
                facecolor="white")
    plt.close(fig)
    print("Saved", out)


def fig_stations(d):
    cmap = LinearSegmentedColormap.from_list(
        "Blues_trunc", plt.get_cmap("Blues")(np.linspace(0.35, 1.0, 256)))
    yrs = d["syears"]
    fig = plt.figure(figsize=(6.5, 3.9))
    ax = fig.add_axes([0.02, 0.17, 0.96, 0.80], projection=PROJ)
    base_axes(ax, land="0.92")
    order = np.argsort(yrs)                 # long records drawn on top
    m = ax.scatter(d["slon"][order], d["slat"][order], c=yrs[order], s=3.0,
                   cmap=cmap, vmin=0, vmax=np.ceil(yrs.max()), linewidths=0,
                   transform=PC, zorder=4, rasterized=True)
    ax.set_title(f"GNSS stations (n = {len(yrs):,})", loc="left",
                 fontsize=10.5, pad=4)
    cax = fig.add_axes([0.25, 0.09, 0.50, 0.035])
    cb = fig.colorbar(m, cax=cax, orientation="horizontal")
    cb.set_label("Record length in 2000\u20132022 (years)")
    cb.outline.set_linewidth(0.5)
    out = os.path.join(OUT_DIR, "fig01b_gnss_stations.png")
    fig.savefig(out, dpi=DPI, bbox_inches="tight", pad_inches=0.05,
                facecolor="white")
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    d = load_all()
    y = d["syears"]
    print(f"stations: {len(y)}, median record {np.median(y):.1f} yr, "
          f"NH fraction {np.mean(d['slat'] > 0) * 100:.0f}%")
    fig_loading(d)
    fig_stations(d)

r"""
residual_kappa_map.py -- spectral index kappa of the real GNSS residuals
(residuals = gnss_up - NTAL - NTOL - HYDL, G:\Focus_Meeting\Stations_residuals\<STA>.csv),
gridded with the same 100-km IDW buffer as residual_amplitude_map.py.

Per station (>= MIN_DAYS observed days, span >= 2 yr):
  1. remove mean + annual + semiannual (LS fit, t from 2000-01-01) -- otherwise the seasonal peaks bias the slope
  2. Lomb-Scargle periodogram (gaps allowed) on N_FREQ log-spaced frequencies
  3. kappa = slope of log10 PSD vs log10 f (OLS) over a frequency band:
       kappa      : 0.5 - 52 cpy  (periods 7 d - 2 yr)   <- mapped
       kappa_low  : 0.5 - 10 cpy  (36 d - 2 yr)
       kappa_high : 10  - 52 cpy  (7 d - 36 d)
     P(f) ~ f^kappa: 0 = white, -1 = flicker, -2 = random walk.
Outputs (G:\Focus_Meeting\residual_amplitude\): station_residual_kappa.csv,
residual_kappa_buffer100km.png / .nc, kappa_land_average.txt, kappa_psd_examples.png
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from pathlib import Path
import numpy as np
import pandas as pd
import netCDF4 as nc
from scipy.signal import lombscargle
from sklearn.neighbors import BallTree
import shapely
import cartopy.io.shapereader as shp
from shapely.ops import unary_union
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

IN = Path(r"G:\Focus_Meeting\Stations_residuals")
META = Path(r"G:\GNSS\NGL_Data\GNSS_Selected_200\station_selection_all_features.csv")
LAND = Path(r"G:\ESMGFZ\DAILY_VERTICAL_05deg\land_mask_05deg.npy")
OUT = Path(r"G:\Focus_Meeting\residual_amplitude")
BUFFER_KM, MIN_DAYS, D0_KM, R_E = 100.0, 730, 10.0, 6371.0
N_FREQ = 300
BANDS = {"kappa": (0.5, 52.0), "kappa_low": (0.5, 10.0), "kappa_high": (10.0, 52.0)}   # cycles / year
F_CPY = np.logspace(np.log10(0.5), np.log10(52.0), N_FREQ)
OUT.mkdir(exist_ok=True)


def deseason(t_yr, y):
    w = 2 * np.pi * t_yr
    A = np.column_stack([np.ones_like(t_yr), np.sin(w), np.cos(w), np.sin(2 * w), np.cos(2 * w)])
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ c


def station_kappa(t_yr, y):
    r = deseason(t_yr, y)
    p = lombscargle(t_yr, r - r.mean(), 2 * np.pi * F_CPY)          # angular frequency in rad / yr
    out = {}
    for k, (f0, f1) in BANDS.items():
        s = (F_CPY >= f0) & (F_CPY <= f1) & (p > 0)
        out[k] = np.polyfit(np.log10(F_CPY[s]), np.log10(p[s]), 1)[0]
    return out, p


meta = pd.read_csv(META, usecols=["Station", "Latitude", "Longitude"]).set_index("Station")
landgeom = unary_union(list(shp.Reader(shp.natural_earth("10m", "physical", "land")).geometries()))
shapely.prepare(landgeom)
rows, examples = [], {}
t_ref = pd.Timestamp("2000-01-01")
for f in sorted(IN.glob("*.csv")):
    if f.stem not in meta.index:
        continue
    d = pd.read_csv(f, usecols=["date", "residuals"], parse_dates=["date"]).dropna()
    if len(d) < MIN_DAYS:
        continue
    t = (d.date - t_ref).dt.days.values / 365.25
    if t[-1] - t[0] < 2.0:
        continue
    k, p = station_kappa(t, d.residuals.values.astype(float))
    rows.append(dict(station=f.stem, lat=meta.loc[f.stem, "Latitude"], lon=((meta.loc[f.stem, "Longitude"] + 180) % 360) - 180,
                     n_days=len(d), span_yr=t[-1] - t[0], **k))
    if len(examples) < 400:
        examples[f.stem] = p
    if len(rows) % 500 == 0:
        print(f"  {len(rows)} stations", flush=True)
st = pd.DataFrame(rows)
st["on_land"] = shapely.contains_xy(landgeom, st.lon.values, st.lat.values)
st.to_csv(OUT / "station_residual_kappa.csv", index=False)
print(f"{len(st)} stations; kappa median {st.kappa.median():.2f} (low {st.kappa_low.median():.2f}, high {st.kappa_high.median():.2f})")

# ---- IDW onto the 0.5 deg grid within the buffer
lat = np.arange(89.75, -90, -0.5)
lon = np.arange(-179.75, 180, 0.5)
LA, LO = np.meshgrid(lat, lon, indexing="ij")
tree = BallTree(np.radians(st[["lat", "lon"]].values), metric="haversine")
ind, dist = tree.query_radius(np.radians(np.c_[LA.ravel(), LO.ravel()]), r=BUFFER_KM / R_E, return_distance=True)
grids = {}
for key in BANDS:
    val = st[key].values
    g = np.full(LA.size, np.nan)
    for i, (ii, dd) in enumerate(zip(ind, dist)):
        if len(ii):
            w = 1.0 / np.maximum(dd * R_E, D0_KM) ** 2
            g[i] = np.sum(w * val[ii]) / w.sum()
    grids[key] = g.reshape(LA.shape)

o = nc.Dataset(OUT / "residual_kappa_buffer100km.nc", "w")
o.createDimension("lat", len(lat)); o.createDimension("lon", len(lon))
o.createVariable("lat", "f4", ("lat",))[:] = lat; o.createVariable("lon", "f4", ("lon",))[:] = lon
for key, (f0, f1) in BANDS.items():
    v = o.createVariable(key, "f4", ("lat", "lon"), fill_value=np.nan); v[:] = grids[key]
    v.long_name = f"PSD spectral index of GNSS residuals, {f0}-{f1} cpy, IDW within {BUFFER_KM:.0f} km"
o.close()

# ---- land averages
land = np.load(LAND)
wlat = np.cos(np.radians(LA))
lines = [f"Spectral index kappa of GNSS residuals (seasonal removed, Lomb-Scargle, P ~ f^kappa), "
         f"{BUFFER_KM:.0f}-km IDW buffer, 0.5 deg grid; {len(st)} stations ({int(st.on_land.sum())} on land)"]
for key, (f0, f1) in BANDS.items():
    g = grids[key]
    m = np.isfinite(g) & land
    lines.append(f"{key:10s} ({f0}-{f1} cpy): LAND gridded area-weighted mean {np.sum(g[m] * wlat[m]) / wlat[m].sum():+.3f}, "
                 f"median {np.median(g[m]):+.3f}, 5-95% {np.percentile(g[m], 5):+.2f}..{np.percentile(g[m], 95):+.2f} | "
                 f"LAND stations mean {st[key][st.on_land].mean():+.3f}, median {st[key][st.on_land].median():+.3f}")
(OUT / "kappa_land_average.txt").write_text("\n".join(lines))
print("\n".join(lines))

# ---- map
g = grids["kappa"]
m = np.isfinite(g) & land
fig = plt.figure(figsize=(16, 8))
ax = plt.axes(projection=ccrs.Robinson()); ax.set_global()
ax.add_feature(cfeature.LAND, facecolor="#eeeeee", zorder=0)
im = ax.pcolormesh(lon, lat, g, cmap="viridis", vmin=-1.6, vmax=0.0, shading="auto", transform=ccrs.PlateCarree(), zorder=1)
ax.add_feature(cfeature.COASTLINE, linewidth=0.4, zorder=2)
ax.add_feature(cfeature.BORDERS, linewidth=0.2, alpha=0.4, zorder=2)
ax.gridlines(linewidth=0.3, alpha=0.4)
cb = plt.colorbar(im, ax=ax, orientation="horizontal", pad=0.04, shrink=0.6, extend="both")
cb.set_label("spectral index κ  (P ∝ f^κ; 0 = white, −1 = flicker, −2 = random walk)")
ax.set_title(f"Real GNSS residuals: PSD spectral index κ (periods 7 d – 2 yr, seasonal removed), {len(st):,} stations, "
             f"IDW within {BUFFER_KM:.0f} km\nland: area-weighted mean κ = {np.sum(g[m] * wlat[m]) / wlat[m].sum():.2f}, "
             f"median {np.median(g[m]):.2f}", fontsize=12)
fig.savefig(OUT / "residual_kappa_buffer100km.png", dpi=150)

# ---- sanity figure: median PSD and kappa histogram
P = np.array(list(examples.values()))
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
ax[0].loglog(F_CPY, np.median(P / np.median(P, 1, keepdims=True), 0), "k", label="median normalised PSD (400 stations)")
for key, (f0, f1) in BANDS.items():
    ax[0].axvspan(f0, f1, alpha=0.05)
ref = F_CPY ** -1.0
ax[0].loglog(F_CPY, ref / ref[np.argmin(abs(F_CPY - 5))], "--", c="grey", label="κ = −1 reference")
ax[0].set_xlabel("frequency [cycles / yr]"); ax[0].set_ylabel("PSD (normalised)"); ax[0].legend(); ax[0].grid(alpha=0.3, which="both")
for key, c in (("kappa", "k"), ("kappa_low", "tab:blue"), ("kappa_high", "tab:red")):
    ax[1].hist(st[key], bins=np.arange(-2.5, 1.0, 0.05), histtype="step", lw=1.5, color=c,
               label=f"{key} {BANDS[key][0]}–{BANDS[key][1]} cpy (median {st[key].median():.2f})")
ax[1].set_xlabel("κ"); ax[1].set_ylabel("stations"); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(OUT / "kappa_psd_examples.png", dpi=130)
print("->", OUT / "residual_kappa_buffer100km.png")

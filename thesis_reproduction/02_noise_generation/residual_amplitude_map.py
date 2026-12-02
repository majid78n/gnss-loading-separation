r"""
residual_amplitude_map.py -- world map of the amplitude of the real GNSS residuals
(residuals = gnss_up - (NTAL + NTOL + HYDL), G:\Focus_Meeting\Stations_residuals\<STA>.csv),
gridded with a 100-km buffer around the stations, comparable with Noise_05deg_amplitude.png.

Station amplitude  A_i = std_t(residual_i(t)) [mm] over observed days (>= MIN_DAYS).
Grid (0.5 deg, same as Noise_05deg): inverse-distance-weighted mean of the stations within
BUFFER_KM of the cell centre (great-circle distance, weight 1/max(d, 10 km)^2); cells with no
station within BUFFER_KM are left empty.
Land average: Natural-Earth 10 m land mask (G:\ESMGFZ\DAILY_VERTICAL_05deg\land_mask_05deg.npy),
area-weighted (cos lat) over covered land cells; also the plain per-station mean/median for land stations.
Outputs (G:\Focus_Meeting\residual_amplitude\): station_residual_amplitude.csv,
residual_amplitude_buffer100km.png, residual_amplitude_buffer100km.nc, land_average.txt
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from pathlib import Path
import numpy as np
import pandas as pd
import netCDF4 as nc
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
NOISE_AMP = Path(r"G:\ESMGFZ\DAILY_VERTICAL_05deg\Noise_05deg_amplitude.nc")
OUT = Path(r"G:\Focus_Meeting\residual_amplitude")
BUFFER_KM, MIN_DAYS, D0_KM = 100.0, 365, 10.0
R_E = 6371.0
OUT.mkdir(exist_ok=True)

# ---- station amplitudes
meta = pd.read_csv(META, usecols=["Station", "Latitude", "Longitude"]).set_index("Station")
rows = []
for f in sorted(IN.glob("*.csv")):
    if f.stem not in meta.index:
        continue
    r = pd.read_csv(f, usecols=["residuals"])["residuals"].dropna().values
    if len(r) < MIN_DAYS:
        continue
    rows.append(dict(station=f.stem, lat=meta.loc[f.stem, "Latitude"], lon=((meta.loc[f.stem, "Longitude"] + 180) % 360) - 180,
                     n_days=len(r), amp_std_mm=r.std(), amp_mad_mm=1.4826 * np.median(np.abs(r - np.median(r)))))
st = pd.DataFrame(rows)
landgeom = unary_union(list(shp.Reader(shp.natural_earth("10m", "physical", "land")).geometries()))
shapely.prepare(landgeom)
st["on_land"] = shapely.contains_xy(landgeom, st.lon.values, st.lat.values)
st.to_csv(OUT / "station_residual_amplitude.csv", index=False)
print(f"{len(st)} stations; amplitude mm: median {st.amp_std_mm.median():.2f}, p5 {st.amp_std_mm.quantile(.05):.2f}, "
      f"p95 {st.amp_std_mm.quantile(.95):.2f}, max {st.amp_std_mm.max():.2f}")

# ---- IDW onto the 0.5 deg grid, only within the buffer
lat = np.arange(89.75, -90, -0.5)
lon = np.arange(-179.75, 180, 0.5)
LA, LO = np.meshgrid(lat, lon, indexing="ij")
tree = BallTree(np.radians(st[["lat", "lon"]].values), metric="haversine")
q = np.radians(np.c_[LA.ravel(), LO.ravel()])
ind, dist = tree.query_radius(q, r=BUFFER_KM / R_E, return_distance=True)
amp = st.amp_std_mm.values
grid = np.full(q.shape[0], np.nan)
nsta = np.zeros(q.shape[0], int)
for k, (ii, dd) in enumerate(zip(ind, dist)):
    if len(ii):
        w = 1.0 / np.maximum(dd * R_E, D0_KM) ** 2
        grid[k] = np.sum(w * amp[ii]) / w.sum()
        nsta[k] = len(ii)
grid, nsta = grid.reshape(LA.shape), nsta.reshape(LA.shape)

o = nc.Dataset(OUT / "residual_amplitude_buffer100km.nc", "w")
o.createDimension("lat", len(lat)); o.createDimension("lon", len(lon))
o.createVariable("lat", "f4", ("lat",))[:] = lat; o.createVariable("lon", "f4", ("lon",))[:] = lon
v = o.createVariable("amplitude", "f4", ("lat", "lon"), fill_value=np.nan); v[:] = grid
v.units, v.long_name = "mm", f"IDW of station residual std within {BUFFER_KM:.0f} km"
o.createVariable("n_stations", "i4", ("lat", "lon"))[:] = nsta
o.close()

# ---- land averages
land = np.load(LAND)
w = np.cos(np.radians(LA))
cov = np.isfinite(grid)
ml = cov & land
noise = np.array(nc.Dataset(NOISE_AMP)["amplitude"][:])
lines = [
    f"Residual amplitude (std of gnss_up - NTAL - NTOL - HYDL), {BUFFER_KM:.0f}-km buffer, 0.5 deg grid",
    f"covered cells: {cov.sum():,} (land {ml.sum():,} = {100 * ml.sum() / land.sum():.1f}% of all land cells)",
    f"LAND, gridded: area-weighted mean {np.sum(grid[ml] * w[ml]) / w[ml].sum():.2f} mm, plain mean {grid[ml].mean():.2f}, "
    f"median {np.median(grid[ml]):.2f}, 5-95% {np.percentile(grid[ml], 5):.2f}-{np.percentile(grid[ml], 95):.2f}",
    f"LAND, per station ({int(st.on_land.sum())} stations): mean {st.amp_std_mm[st.on_land].mean():.2f} mm, "
    f"median {st.amp_std_mm[st.on_land].median():.2f}",
    f"all covered cells (incl. coastal ocean within buffer): area-weighted mean {np.sum(grid[cov] * w[cov]) / w[cov].sum():.2f} mm",
    f"synthetic Noise_05deg on the SAME covered land cells: area-weighted mean {np.sum(noise[ml] * w[ml]) / w[ml].sum():.2f} mm, "
    f"median {np.median(noise[ml]):.2f}",
]
(OUT / "land_average.txt").write_text("\n".join(lines))
print("\n".join(lines))

# ---- map (same projection / colour scale as the noise map)
vmax = 14.0
fig = plt.figure(figsize=(16, 8))
ax = plt.axes(projection=ccrs.Robinson()); ax.set_global()
ax.add_feature(cfeature.LAND, facecolor="#eeeeee", zorder=0)
im = ax.pcolormesh(lon, lat, grid, cmap="magma_r", vmin=0, vmax=vmax, shading="auto", transform=ccrs.PlateCarree(), zorder=1)
ax.add_feature(cfeature.COASTLINE, linewidth=0.4, zorder=2)
ax.add_feature(cfeature.BORDERS, linewidth=0.2, alpha=0.4, zorder=2)
ax.gridlines(linewidth=0.3, alpha=0.4)
cb = plt.colorbar(im, ax=ax, orientation="horizontal", pad=0.04, shrink=0.6, extend="max")
cb.set_label("GNSS residual amplitude = temporal std [mm]  (same scale as the Noise_05deg map)")
ax.set_title(f"Real GNSS residuals (GNSS − NTAL − NTOL − HYDL), {len(st):,} stations, IDW within {BUFFER_KM:.0f} km "
             f"(blank = no station)\nland: area-weighted mean {np.sum(grid[ml] * w[ml]) / w[ml].sum():.2f} mm, "
             f"median {np.median(grid[ml]):.2f} mm", fontsize=12)
fig.savefig(OUT / "residual_amplitude_buffer100km.png", dpi=150)
print("->", OUT / "residual_amplitude_buffer100km.png")

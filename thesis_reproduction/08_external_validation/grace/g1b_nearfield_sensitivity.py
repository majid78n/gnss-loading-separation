r"""
g1b_nearfield_sensitivity.py -- sensitivity of the point-mass discretisation in the near field.
For every station, land cells (ice sheets excluded, as in CSR_land_noice) with psi < 1 deg are re-integrated over
10 x 10 sub-cells (mean of G over the sub-cell centres, as variant R4 of the MSc re-implementation); the change of
the station series is stored as CSR_land_noice_nearfield_delta (mm).  Reads the same inputs as g1.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import cartopy.io.shapereader as shpreader
import shapely

D = Path(r"G:\Thesis\GRACE_integration\data")
CSR = r"G:\ESMGFZ\GRACE\input\CSR_GRACE_GRACE-FO_RL0603_Mascons_all-corrections.nc"
LMF = r"G:\ESMGFZ\GRACE\input\CSR_GRACE_GRACE-FO_RL06_Mascons_v02_LandMask.nc"
FAR = pd.read_csv(r"G:\ESMGFZ\GRACE\input\Farrell_A5_Radial_Green_Function.csv")
TH, GT = FAR.theta_deg.values, FAR.radial_1kg_m.values
R_GRID = 6378136.3
G0 = xr.open_dataset(D / "grace_loading_igs629.nc")


def ang(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.deg2rad, (lat1, lon1, lat2, lon2))
    dlon = np.arctan2(np.sin(lon2 - lon1), np.cos(lon2 - lon1))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return np.rad2deg(2 * np.arcsin(np.sqrt(np.clip(a, 0, 1))))


ds = xr.open_dataset(CSR, decode_times=False)
lat, lon = ds.lat.values.astype(float), ds.lon.values.astype(float)
LM = xr.open_dataset(LMF).LO_val.values
LAT2, LON2 = np.meshgrid(lat, lon, indexing="ij")
la = np.deg2rad(lat); h = np.deg2rad(0.25) / 2
A = R_GRID ** 2 * np.deg2rad(0.25) * (np.sin(la + h) - np.sin(la - h))
rd = shpreader.Reader(r"C:\Users\Majid\.local\share\cartopy\shapefiles\natural_earth\cultural\ne_110m_admin_0_countries.shp")
ICE = shapely.union_all([r.geometry for r in rd.records() if r.attributes["ADMIN"] in ("Greenland", "Antarctica")])
icem = shapely.contains_xy(ICE, ((LON2 + 180) % 360) - 180, LAT2) | (LAT2 < -60)
MASKS = {"land_noice": (LM == 1) & ~icem, "ice": (LM == 1) & icem}
LW = ds.lwe_thickness.values.astype(np.float32)
MASKS["ocean"] = (LM != 1) & np.isfinite(LW[0])
off = (np.arange(10) + 0.5) / 10 - 0.5
oy, ox = [v.ravel() * 0.25 for v in np.meshgrid(off, off, indexing="ij")]
deltas = {k: np.zeros((LW.shape[0], G0.sizes["station"])) for k in MASKS}
minpsi = []
for s, (sl, so) in enumerate(zip(G0.lat.values, G0.lon.values)):
    box0 = (np.abs(LAT2 - sl) <= 1.3) & (np.abs(((LON2 - so % 360 + 180) % 360) - 180) <= 1.3 / max(np.cos(np.deg2rad(sl)), 0.05))
    for key, ok in MASKS.items():
        ii, jj = np.nonzero(box0 & ok)
        psi = ang(sl, so, LAT2[ii, jj], LON2[ii, jj])
        if key == "land_noice":
            minpsi.append(psi.min() if len(psi) else np.nan)
        near = psi < 1.0
        ii, jj, psi = ii[near], jj[near], psi[near]
        if not len(ii):
            continue
        gp = np.interp(psi, TH, GT)
        gs = np.array([np.interp(ang(sl, so, LAT2[i, j] + oy, LON2[i, j] + ox), TH, GT).mean() for i, j in zip(ii, jj)])
        mass = 1025.0 / 100.0 * LW[:, ii, jj].astype(np.float64) * A[ii][None, :]
        deltas[key][:, s] = np.nan_to_num(mass) @ (gs - gp)
delta = deltas["land_noice"]
out = G0.copy()
for k, v in deltas.items():
    out[f"nf_delta_{k}"] = (("time", "station"), v * 1e3)
out["CSR_land_noice_nf"] = out.CSR_land_noice + out.nf_delta_land_noice
out["CSR_land_nf"] = out.CSR_land + out.nf_delta_land_noice + out.nf_delta_ice
out["CSR_ocean_nf"] = out.CSR_ocean + out.nf_delta_ocean
out["min_psi_land_deg"] = (("station",), np.array(minpsi))
G0.close()
out.load().to_netcdf(D / "grace_loading_igs629_nf.nc")
rms = np.sqrt(np.mean((delta * 1e3) ** 2, 0))
print("near-field delta RMS (mm): median %.3f, 90th %.3f, max %.3f at %s" % (np.median(rms), np.percentile(rms, 90), rms.max(), out.station.values[rms.argmax()]))
print("min psi to a land cell centre (deg):", np.nanmin(minpsi))

r"""
g1_grace_loading_igs.py -- GRACE/GRACE-FO elastic vertical loading at the 629 IGS stations of the paper's
real-data evaluation (Sect. 4.5).  Written for the manuscript integration (28 Nov 2026).

Implementation = the verified MSc CSR pipeline (G:\ESMGFZ\GRACE\code\GRACE_HYDL_FINAL_PIPELINE.py), in the
independent re-implementation G:\MSc_Research_Reconstruction\code\posthoc_grace.py, which reproduces the production
output station_hydl.nc to 0.0042 mm (max).  Same constants, grid, mask, Green's function and interpolation:
    u_s(t) = sum_i rho_w * h_i(t)/100 * A_i * G(psi_is)                (point mass at each 0.25 deg cell centre)
    A_i    = R^2 * dlam * (sin phi_N - sin phi_S),  R = 6378136.3 m
    G(psi) = T_A5(psi) * 1e-12 / (a * psi[rad]),   a = 6.371e6 m, linear interpolation of Farrell (1972) Table A5
    rho_w  = 1025 kg m^-3 (CSR metadata);  JPL: rho_w = 1000 kg m^-3, 0.5 deg grid, JPL CRI land_mask
Variants
    CSR_land        land cells of the CSR land mask (LO_val = 1)                       [= MSc production load]
    CSR_land_noice  CSR_land without Greenland + Antarctica (Natural Earth 1:110m polygons, plus all land < 60 S)
    CSR_ocean       ocean cells only (to form land + ocean)
    JPL_land, JPL_land_noice   JPL RL06.3Mv04 CRI equivalents (solution-spread check)
Inputs are read only.  Output: ..\data\grace_loading_igs629.nc (mm, positive up, one value per GRACE solution).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import cartopy.io.shapereader as shpreader
import shapely

OUT = Path(r"G:\Thesis\GRACE_integration\data"); OUT.mkdir(parents=True, exist_ok=True)
CSR = r"G:\ESMGFZ\GRACE\input\CSR_GRACE_GRACE-FO_RL0603_Mascons_all-corrections.nc"
LMF = r"G:\ESMGFZ\GRACE\input\CSR_GRACE_GRACE-FO_RL06_Mascons_v02_LandMask.nc"
JPL = r"G:\GNSS\GRACE_Validation\raw_mascon_cri\GRCTellus.JPL.200204_202605.GLO.RL06.3M.MSCNv04CRI.nc"
FAR = pd.read_csv(r"G:\ESMGFZ\GRACE\input\Farrell_A5_Radial_Green_Function.csv")
R_GRID, A_LOVE = 6378136.3, 6.371e6
TH, GT = FAR.theta_deg.values, FAR.radial_1kg_m.values

z = np.load(r"G:\Focus_Meeting\igs_real_gnss\series_igs_2000_2022.npz")
ST = pd.DataFrame({"station": z["stations"], "latitude": z["lat"], "longitude": z["lon"]})
print("stations", len(ST))


def G_lin(psi):
    assert psi.min() >= 0 and psi.max() <= TH[-1] + 1e-9
    return np.interp(psi, TH, GT)


def ang(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.deg2rad, (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = np.arctan2(np.sin(lon2 - lon1), np.cos(lon2 - lon1))
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return np.rad2deg(2 * np.arcsin(np.sqrt(np.clip(a, 0, 1))))


def areas(lat, d):
    la, h = np.deg2rad(lat), np.deg2rad(d) / 2
    return R_GRID ** 2 * np.deg2rad(d) * (np.sin(la + h) - np.sin(la - h))


def loading(mass, clat, clon, chunk=16):
    """mass (T,N) kg (float32 ok) -> (T,S) metres."""
    out = np.zeros((mass.shape[0], len(ST)))
    CH = 120_000                                                       # cell blocks keep float64 memory small
    blocks = [np.nan_to_num(mass[:, c0:c0 + CH]).astype(np.float64) for c0 in range(0, mass.shape[1], CH)] \
        if mass.shape[1] <= 400_000 else None
    for s0 in range(0, len(ST), chunk):
        ss = ST.iloc[s0:s0 + chunk]
        Gm = np.column_stack([G_lin(ang(r.latitude, r.longitude, clat, clon)) for _, r in ss.iterrows()])
        acc = np.zeros((mass.shape[0], len(ss)))
        for b, c0 in enumerate(range(0, mass.shape[1], CH)):
            mb = blocks[b] if blocks is not None else np.nan_to_num(mass[:, c0:c0 + CH]).astype(np.float64)
            acc += mb @ Gm[c0:c0 + CH]
        out[:, s0:s0 + len(ss)] = acc
    return out


rd = shpreader.Reader(r"C:\Users\Majid\.local\share\cartopy\shapefiles\natural_earth\cultural\ne_110m_admin_0_countries.shp")
ICE = shapely.union_all([r.geometry for r in rd.records() if r.attributes["ADMIN"] in ("Greenland", "Antarctica")])


def is_ice(clat, clon):
    return shapely.contains_xy(ICE, ((clon + 180) % 360) - 180, clat) | (clat < -60)


# ------------------------------------------------------------------ CSR RL06.3 (0.25 deg)
ds = xr.open_dataset(CSR, decode_times=False)
assert str(ds.lwe_thickness.attrs.get("units", ds.lwe_thickness.attrs.get("Units"))).lower() == "cm"
lat, lon = ds.lat.values.astype(float), ds.lon.values.astype(float)
tC_days, tbC = ds.time.values.astype(float), ds.time_bounds.values.astype(float)
LM = xr.open_dataset(LMF).LO_val.values
LAT2, LON2 = np.meshgrid(lat, lon, indexing="ij")
A2 = np.broadcast_to(areas(lat, 0.25)[:, None], LM.shape)
assert abs(areas(lat, 0.25).sum() * 1440 / (4 * np.pi * R_GRID ** 2) - 1) < 1e-6
land = LM == 1
LW = ds.lwe_thickness.values.astype(np.float32)                       # (T,720,1440) cm
rho = 1025.0
cl, co, ca = LAT2[land], LON2[land], A2[land]
mland = (rho / 100.0) * LW[:, land] * ca[None, :].astype(np.float32)
print("CSR land cells", land.sum(), "epochs", len(tC_days))
ice = is_ice(cl, co)
H_land = loading(mland, cl, co)
H_noice = loading(mland[:, ~ice], cl[~ice], co[~ice])
land_total = np.nansum(mland.astype(np.float64), 1)
del mland
oc = ~land & np.isfinite(LW[0])
ol, oo, oa = LAT2[oc], LON2[oc], A2[oc]
mocean = (rho / 100.0) * LW[:, oc] * oa[None, :].astype(np.float32)
del LW
H_ocean = loading(mocean, ol, oo)
ocean_total = np.nansum(mocean.astype(np.float64), 1)
del mocean
print("CSR ocean cells", oc.sum(), " ice cells", ice.sum())

# ------------------------------------------------------------------ JPL RL06.3Mv04 CRI (0.5 deg)
dj = xr.open_dataset(JPL, decode_times=False)
jl, jo = dj.lat.values.astype(float), dj.lon.values.astype(float)
jm = dj.land_mask.values == 1
JLAT, JLON = np.meshgrid(jl, jo, indexing="ij")
JA = np.broadcast_to(areas(jl, 0.5)[:, None], jm.shape)
JW = dj.lwe_thickness.values.astype(np.float32)
jcl, jco, jca = JLAT[jm], JLON[jm], JA[jm]
mj = 10.0 * JW[:, jm] * jca[None, :].astype(np.float32)               # rho 1000 /100
jice = is_ice(jcl, jco)
HJ_land = loading(mj, jcl, jco)
HJ_noice = loading(mj[:, ~jice], jcl[~jice], jco[~jice])
tJ_days = dj.time.values.astype(float)
tbJ = dj.time_bounds.values.astype(float) if "time_bounds" in dj else np.full((len(tJ_days), 2), np.nan)
del JW, mj

# island flag (no CSR land cell within +-1 deg box), as in the MSc analysis_grace.py
isl = []
for _, r in ST.iterrows():
    near = (np.abs(LAT2 - r.latitude) <= 1) & (np.abs(((LON2 - r.longitude % 360 + 180) % 360) - 180) <= 1)
    isl.append(not bool(land[near].any()))
ST["island_no_land_within_1deg"] = isl

t0 = pd.Timestamp("2002-01-01")
tC = t0 + pd.to_timedelta(tC_days, "D"); tJ = t0 + pd.to_timedelta(tJ_days, "D")
xr.Dataset(
    {"CSR_land": (("time", "station"), H_land * 1e3), "CSR_land_noice": (("time", "station"), H_noice * 1e3),
     "CSR_ocean": (("time", "station"), H_ocean * 1e3),
     "CSR_time_bounds_days": (("time", "nb"), tbC),
     "CSR_land_mass_total_kg": (("time",), land_total), "CSR_ocean_mass_total_kg": (("time",), ocean_total),
     "JPL_land": (("time_jpl", "station"), HJ_land * 1e3), "JPL_land_noice": (("time_jpl", "station"), HJ_noice * 1e3),
     "JPL_time_bounds_days": (("time_jpl", "nb"), tbJ)},
    coords=dict(time=tC.values, time_jpl=tJ.values, station=ST.station.values,
                lat=("station", ST.latitude.values), lon=("station", ST.longitude.values),
                island=("station", ST.island_no_land_within_1deg.values)),
    attrs=dict(units="mm, positive up", note="elastic vertical loading, Farrell (1972) A5 Green's function (CE frame), "
               "point mass per grid cell; one value per GRACE solution; see g1_grace_loading_igs.py")
).to_netcdf(OUT / "grace_loading_igs629.nc")
print("islands", int(ST.island_no_land_within_1deg.sum()), "-> saved", OUT / "grace_loading_igs629.nc")

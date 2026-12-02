r"""g1c_frame_indicator.py -- order-of-magnitude indicator of the CM-CE frame difference at the 629 IGS stations:
radial projection of the load moment of the total (land + ocean) CSR mass anomaly divided by Earth's mass,
d_s(t) = (sum_i M_i(t) r_i) . e_s / M_E  (as variant R8 of the MSc re-implementation).  Not a frame transformation."""
from pathlib import Path
import numpy as np, xarray as xr, pandas as pd
D = Path(r"G:\Thesis\GRACE_integration\data")
ds = xr.open_dataset(r"G:\ESMGFZ\GRACE\input\CSR_GRACE_GRACE-FO_RL0603_Mascons_all-corrections.nc", decode_times=False)
lat, lon = ds.lat.values.astype(float), ds.lon.values.astype(float)
R, ME = 6378136.3, 5.9722e24
la, h = np.deg2rad(lat), np.deg2rad(0.125)
A = R ** 2 * np.deg2rad(0.25) * (np.sin(la + h) - np.sin(la - h))
LAT2, LON2 = np.meshgrid(np.deg2rad(lat), np.deg2rad(lon), indexing="ij")
xyz = np.stack([np.cos(LAT2) * np.cos(LON2), np.cos(LAT2) * np.sin(LON2), np.sin(LAT2)]).reshape(3, -1)
LW = ds.lwe_thickness.values.astype(np.float32)
mom = np.zeros((LW.shape[0], 3))
for k in range(LW.shape[0]):
    m = np.nan_to_num(1025.0 / 100.0 * LW[k].astype(np.float64) * A[:, None]).ravel()
    mom[k] = xyz @ m * R
G = xr.open_dataset(D / "grace_loading_igs629_nf.nc")
sl, so = np.deg2rad(G.lat.values), np.deg2rad(G.lon.values)
es = np.stack([np.cos(sl) * np.cos(so), np.cos(sl) * np.sin(so), np.sin(sl)])
d = (mom / ME) @ es * 1e3                                   # mm
t = pd.DatetimeIndex(G.time.values); inside = t <= pd.Timestamp("2022-12-31")
dd = d[inside] - d[inside].mean(0)
rms = np.sqrt((dd ** 2).mean(0))
ty = (t[inside] - t[inside][0]).days.values / 365.25
L = np.column_stack([np.ones_like(ty), ty]); ddt = dd - L @ np.linalg.lstsq(L, dd, rcond=None)[0]
rmsd = np.sqrt((ddt ** 2).mean(0))
pd.DataFrame({"station": G.station.values, "deg1_indicator_rms_mm": rms, "deg1_indicator_rms_detrended_mm": rmsd}).to_csv(D / "frame_indicator_igs629.csv", index=False)
print("CM-CE indicator RMS (mm, 2002-2022): median %.2f, 90th %.2f, max %.2f" % (np.median(rms), np.percentile(rms, 90), rms.max()))
print("detrended: median %.2f, 90th %.2f, max %.2f" % (np.median(rmsd), np.percentile(rmsd, 90), rmsd.max()))

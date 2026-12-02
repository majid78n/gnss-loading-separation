r"""g5_check_vs_msc_production.py -- the point-mass land series of g1 (CSR_land) vs the MSc production output
G:\ESMGFZ\GRACE\output\station_hydl.nc at the stations common to both sets."""
import numpy as np, pandas as pd, xarray as xr
p = xr.open_dataset(r"G:\ESMGFZ\GRACE\output\station_hydl.nc", decode_times=False)
g = xr.open_dataset(r"G:\Thesis\GRACE_integration\data\grace_loading_igs629.nc")
names = [str(s) for s in p.station.values]
rows = []
for s in [str(x) for x in g.station.values if str(x) in names]:
    d = g.CSR_land.sel(station=s).values - p.HYDL_m.sel(station=s).values * 1000
    rows.append(dict(station=s, max_abs_diff_mm=float(np.nanmax(np.abs(d))), rms_diff_mm=float(np.sqrt(np.nanmean(d ** 2)))))
T = pd.DataFrame(rows); T.to_csv(r"G:\Thesis\GRACE_integration\data\check_vs_msc_production.csv", index=False)
print(len(T), "common stations; max |diff| = %.5f mm; max RMS = %.6f mm" % (T.max_abs_diff_mm.max(), T.rms_diff_mm.max()))

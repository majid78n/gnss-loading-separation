"""Preparation of the gridded loading products: sub-daily -> daily means, and 2 x 2 conservative regridding.

Thesis reference: Sect. 1.4.1, Eq. (1.1).
Origin: thesis_reproduction/01_data_preparation/export_global_daily.py and regrid_to_1deg.py. The numerical
operations are unchanged; paths, variable names and steps per day are now arguments instead of constants.
"""
from __future__ import annotations

import glob
from pathlib import Path

import netCDF4 as nc
import numpy as np


def daily_mean(arr: np.ndarray, steps_per_day: int) -> np.ndarray:
    """(nt, lat, lon) sub-daily values -> (nt // steps_per_day, lat, lon) daily means.
    Incomplete trailing days are dropped. steps_per_day = 8 for the 3-hourly ESMGFZ NTAL/NTOL."""
    if steps_per_day == 1:
        return arr
    ndays = arr.shape[0] // steps_per_day
    return arr[:ndays * steps_per_day].reshape(ndays, steps_per_day, *arr.shape[1:]).mean(1)


def export_daily(files, out_path, steps_per_day: int, variable: str = "duV", name: str = "source",
                 lat_name: str = "lat", lon_name: str = "lon") -> Path:
    """Concatenate (e.g. yearly) NetCDF files in the given order into one daily NetCDF with variable `up` (m),
    time = days since the first day of the first file (the thesis files start on 2000-01-01).
    Writes to <out>.part first and renames at the end; skips an existing output."""
    out = Path(out_path)
    if out.exists():
        print(f"{out} exists, skipping")
        return out
    files = [str(f) for f in files]
    with nc.Dataset(files[0]) as d:
        LAT = d.variables[lat_name][:].astype(np.float32)
        LON = d.variables[lon_name][:].astype(np.float32)
    tmp = out.with_suffix(".nc.part")
    with nc.Dataset(tmp, "w") as ds:
        ds.createDimension("time", None)
        ds.createDimension("lat", len(LAT)); ds.createDimension("lon", len(LON))
        ds.createVariable("lat", "f4", ("lat",))[:] = LAT
        ds.createVariable("lon", "f4", ("lon",))[:] = LON
        tv = ds.createVariable("time", "i4", ("time",)); tv.units = "days since 2000-01-01"
        up = ds.createVariable("up", "f4", ("time", "lat", "lon"), zlib=True, complevel=4,
                               chunksizes=(64, len(LAT), len(LON)))
        up.units = "m"; up.long_name = f"{name} vertical displacement (daily)"
        doff = 0
        for f in files:
            with nc.Dataset(f) as d:
                block = daily_mean(d.variables[variable][:].astype(np.float32), steps_per_day)
            n = block.shape[0]
            up[doff:doff + n] = block
            tv[doff:doff + n] = np.arange(doff, doff + n)
            doff += n
            print(f"  {name} {Path(f).name}: +{n} days (total {doff})", flush=True)
    tmp.rename(out)
    return out


def conservative_2x2(block: np.ndarray, w2: np.ndarray) -> np.ndarray:
    """block (n, ny, 2, nx, 2), w2 (ny, 2) cos-latitude weights of the fine rows -> (n, ny, nx).
    Each coarse cell = area-weighted mean of its 2 x 2 fine cells (weights cos(lat), equal in longitude)."""
    num = (block * w2[None, :, :, None, None]).sum(axis=(2, 4))
    den = (2.0 * w2.sum(1))[None, :, None]
    return num / den


def regrid_2x2(in_path, out_path, chunk_days: int = 300) -> Path:
    """Regrid a daily `up` NetCDF by conservative 2 x 2 block averaging (0.5 deg -> 1 deg in the thesis)."""
    out = Path(out_path)
    if out.exists():
        print(f"{out} exists, skipping")
        return out
    din = nc.Dataset(in_path)
    lat = din.variables["lat"][:].astype(np.float64)
    lon = din.variables["lon"][:].astype(np.float64)
    if lat.size % 2 or lon.size % 2:
        din.close()
        raise ValueError("grid dimensions must be even for 2 x 2 block averaging")
    ny, nx = lat.size // 2, lon.size // 2
    new_lat = lat.reshape(ny, 2).mean(1).astype(np.float32)
    new_lon = lon.reshape(nx, 2).mean(1).astype(np.float32)
    w2 = np.cos(np.deg2rad(lat)).reshape(ny, 2)
    T = din.dimensions["time"].size
    tmp = out.with_suffix(".nc.part")
    dout = nc.Dataset(tmp, "w")
    dout.createDimension("time", None)
    dout.createDimension("lat", ny); dout.createDimension("lon", nx)
    dout.createVariable("lat", "f4", ("lat",))[:] = new_lat
    dout.createVariable("lon", "f4", ("lon",))[:] = new_lon
    tv = dout.createVariable("time", "i4", ("time",)); tv.units = "days since 2000-01-01"
    up = dout.createVariable("up", "f4", ("time", "lat", "lon"), zlib=True, complevel=4, chunksizes=(64, ny, nx))
    up.units = din.variables["up"].units
    up.long_name = din.variables["up"].long_name + " (1-deg, conservative)"
    up.regrid = "conservative area-weighted 2x2 block mean"
    for t0 in range(0, T, chunk_days):
        t1 = min(t0 + chunk_days, T)
        blk = din.variables["up"][t0:t1].astype(np.float32)
        blk = blk.reshape(blk.shape[0], ny, 2, nx, 2)
        up[t0:t1] = conservative_2x2(blk, w2).astype(np.float32)
        tv[t0:t1] = np.arange(t0, t1)
    din.close(); dout.close()
    tmp.rename(out)
    return out


def sorted_files(pattern: str):
    """Files matching a glob pattern, sorted by name (yearly files must sort chronologically)."""
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no file matches {pattern}")
    return files

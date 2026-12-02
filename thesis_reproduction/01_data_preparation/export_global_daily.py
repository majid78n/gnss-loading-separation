"""
Export the VERTICAL (Up) component of all five sources as global daily grids,
one NetCDF file per source, on the ESMGFZ 0.5-deg grid (2000-2022).

    NTAL, NTOL : read 3-hourly NetCDF  -> averaged to daily
    HYDL       : read daily NetCDF
    Noise      : Hector yearly .npz    (SYNTH_RESID_HECTOR)
    Residual   : synthetic yearly .npz (SYNTH_RESID)

Output (G:/ESMGFZ/DAILY_VERTICAL/<source>.nc): variable ``up(time, lat, lon)`` in
metres, with ``time`` = days since 2000-01-01. NetCDF is used instead of CSV
because a global CSV would be ~90 GB per source and slow to read; a NetCDF opens
instantly with xarray and lets you slice any cell/time range.

Writing is streamed year by year (low memory) and skips sources already done.
"""
import glob
from pathlib import Path
import numpy as np
import netCDF4 as nc

OUT_DIR = Path(r"G:/ESMGFZ/DAILY_VERTICAL")
VAR = "duV"
SOURCES = {                      # name -> (kind, directory, steps_per_day)
    "NTAL":     ("nc",  r"G:/ESMGFZ/NTAL", 8),
    "NTOL":     ("nc",  r"G:/ESMGFZ/NTOL", 8),
    "HYDL":     ("nc",  r"G:/ESMGFZ/HYDL", 1),
    "Noise":    ("npz", r"G:/ESMGFZ/SYNTH_RESID_HECTOR", None),
    "Residual": ("npz", r"G:/ESMGFZ/SYNTH_RESID", None),
}


def year_block(kind, path, spd, y):
    """Return this year's daily (ndays, lat, lon) vertical block, in metres."""
    if kind == "nc":
        with nc.Dataset(path) as d:
            arr = d.variables[VAR][:].astype(np.float32)          # (nt, lat, lon)
        if spd == 8:
            ndays = arr.shape[0] // 8
            arr = arr[:ndays * 8].reshape(ndays, 8, *arr.shape[1:]).mean(1)
        return arr
    else:
        d = np.load(path, mmap_mode="r")
        return np.asarray(d["duV"]).astype(np.float32)


def export_source(name, kind, directory, spd, LAT, LON):
    out = OUT_DIR / f"{name}.nc"
    if out.exists():
        print(f"  {name}: exists, skipping"); return
    files = sorted(glob.glob(str(Path(directory) / "*.nc" if kind == "nc" else Path(directory) / "*.npz")))
    tmp = out.with_suffix(".nc.part")
    with nc.Dataset(tmp, "w") as ds:
        ds.createDimension("time", None)
        ds.createDimension("lat", len(LAT)); ds.createDimension("lon", len(LON))
        ds.createVariable("lat", "f4", ("lat",))[:] = LAT
        ds.createVariable("lon", "f4", ("lon",))[:] = LON
        tv = ds.createVariable("time", "i4", ("time",))
        tv.units = "days since 2000-01-01"
        up = ds.createVariable("up", "f4", ("time", "lat", "lon"),
                               zlib=True, complevel=4, chunksizes=(64, len(LAT), len(LON)))
        up.units = "m"; up.long_name = f"{name} vertical displacement (daily)"
        doff = 0
        for f in files:
            y = int(Path(f).stem[-4:])
            block = year_block(kind, f, spd, y)
            n = block.shape[0]
            up[doff:doff + n] = block
            tv[doff:doff + n] = np.arange(doff, doff + n)
            doff += n
            print(f"  {name} {y}: +{n} days (total {doff})", flush=True)
    tmp.rename(out)
    print(f"  {name}: saved {out}  ({out.stat().st_size/1e9:.1f} GB)")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with nc.Dataset(sorted(glob.glob(r"G:/ESMGFZ/HYDL/*.nc"))[0]) as d:
        LAT = d.variables["lat"][:].astype(np.float32)
        LON = d.variables["lon"][:].astype(np.float32)
    for name, (kind, directory, spd) in SOURCES.items():
        print(f"exporting {name} ...", flush=True)
        export_source(name, kind, directory, spd, LAT, LON)
    print("done ->", OUT_DIR)


if __name__ == "__main__":
    main()

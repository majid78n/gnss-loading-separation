"""
Regrid the 0.5-deg global daily vertical NetCDFs to 1-deg by CONSERVATIVE
(area-weighted) 2x2 block averaging.

Each 1-deg cell = area-weighted mean of the four 0.5-deg cells it covers,
weights = cos(latitude) (cells shrink toward the poles). Reduces the volume ~4x.

    in : G:/ESMGFZ/DAILY_VERTICAL/<src>.nc      up(time, 360, 720)
    out: G:/ESMGFZ/DAILY_VERTICAL_1deg/<src>.nc up(time, 180, 360)

Streamed in time chunks so memory stays small. Resumable (skips finished files).
"""
import glob
from pathlib import Path
import numpy as np
import netCDF4 as nc

IN_DIR = Path(r"G:/ESMGFZ/DAILY_VERTICAL")
OUT_DIR = Path(r"G:/ESMGFZ/DAILY_VERTICAL_1deg")
CHUNK = 300                                   # days per read


def conservative_2x2(block, w2):
    """block: (n, 180, 2, 360, 2) ; w2: (180, 2) cos-lat weights -> (n,180,360)."""
    num = (block * w2[None, :, :, None, None]).sum(axis=(2, 4))
    den = (2.0 * w2.sum(1))[None, :, None]
    return num / den


def regrid(path):
    out = OUT_DIR / path.name
    if out.exists():
        print(f"  {path.name}: exists, skip"); return
    din = nc.Dataset(path)
    lat = din.variables["lat"][:].astype(np.float64)
    lon = din.variables["lon"][:].astype(np.float64)
    ny, nx = lat.size // 2, lon.size // 2
    new_lat = lat.reshape(ny, 2).mean(1).astype(np.float32)      # 1-deg centres
    new_lon = lon.reshape(nx, 2).mean(1).astype(np.float32)
    w2 = np.cos(np.deg2rad(lat)).reshape(ny, 2)                  # area weights
    T = din.dimensions["time"].size

    tmp = out.with_suffix(".nc.part")
    dout = nc.Dataset(tmp, "w")
    dout.createDimension("time", None)
    dout.createDimension("lat", ny); dout.createDimension("lon", nx)
    dout.createVariable("lat", "f4", ("lat",))[:] = new_lat
    dout.createVariable("lon", "f4", ("lon",))[:] = new_lon
    tv = dout.createVariable("time", "i4", ("time",))
    tv.units = "days since 2000-01-01"
    up = dout.createVariable("up", "f4", ("time", "lat", "lon"),
                             zlib=True, complevel=4, chunksizes=(64, ny, nx))
    up.units = din.variables["up"].units
    up.long_name = din.variables["up"].long_name + " (1-deg, conservative)"
    up.regrid = "conservative area-weighted 2x2 block mean from 0.5deg"

    for t0 in range(0, T, CHUNK):
        t1 = min(t0 + CHUNK, T)
        blk = din.variables["up"][t0:t1].astype(np.float32)      # (n,360,720)
        n = blk.shape[0]
        blk = blk.reshape(n, ny, 2, nx, 2)
        up[t0:t1] = conservative_2x2(blk, w2).astype(np.float32)
        tv[t0:t1] = np.arange(t0, t1)
    din.close(); dout.close()
    tmp.rename(out)
    print(f"  {path.name}: {T}x{ny}x{nx}  saved ({out.stat().st_size/1e9:.1f} GB)")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for f in sorted(IN_DIR.glob("*.nc")):
        print(f"regridding {f.name} ...", flush=True)
        regrid(f)
    print("done ->", OUT_DIR)


if __name__ == "__main__":
    main()

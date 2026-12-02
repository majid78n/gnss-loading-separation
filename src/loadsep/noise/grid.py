"""Write a synthetic-noise grid in the format read by the training pipeline.

Output NetCDF (same layout as the thesis noise cube):
    up(time, lat, lon)  float32, metres, NaN where no noise was generated
    generated(lat, lon) uint8, 1 where a series was generated
    global attributes   d_input, white_fraction_input, powerlaw_fraction_input, sigma_drive_mm, warmup_days, seed

Cells: every cell where the reference grid (e.g. HYDL) is finite on the first day (land cells for ESMGFZ HYDL).
Every cell gets an independent realisation; the random stream of a cell depends only on (seed, cell index), so the
output does not depend on how cells are batched.
"""
from __future__ import annotations

from pathlib import Path

import netCDF4 as nc
import numpy as np

from ..io.grids import open_up
from .hector import NoiseParams, simulate


def generate_noise_grid(reference_grid, out_path, params: NoiseParams = NoiseParams(), seed: int = 0,
                        n_days: int | None = None, variable: str = "up", batch_cells: int = 256) -> Path:
    out = Path(out_path)
    if out.exists():
        raise FileExistsError(f"{out} exists; remove it or choose another name")
    ds, v, _ = open_up(reference_grid, variable)
    lat, lon = ds["lat"][:], ds["lon"][:]
    n_days = int(n_days or v.shape[0])
    cells = np.isfinite(np.ma.filled(v[0], np.nan))
    ds.close()
    li, lj = np.where(cells)
    tmp = out.with_suffix(".nc.part")
    with nc.Dataset(tmp, "w") as d:
        d.createDimension("time", n_days); d.createDimension("lat", len(lat)); d.createDimension("lon", len(lon))
        d.createVariable("lat", "f4", ("lat",))[:] = lat
        d.createVariable("lon", "f4", ("lon",))[:] = lon
        tv = d.createVariable("time", "f8", ("time",)); tv.units = "days since 2000-01-01"; tv[:] = np.arange(n_days)
        up = d.createVariable("up", "f4", ("time", "lat", "lon"), zlib=True, complevel=4,
                              chunksizes=(n_days, 1, 1) if n_days <= 16384 else None, fill_value=np.float32(np.nan))
        up.units = "m"
        up.long_name = "synthetic white + power-law noise (Hector driving-noise model, re-implementation)"
        g = d.createVariable("generated", "u1", ("lat", "lon"), fill_value=np.uint8(255))
        g[:] = cells.astype(np.uint8)
        d.description = ("Synthetic noise generated with loadsep.noise (re-implementation of Hector's white + "
                         "power-law driving-noise model). Cells without a reference value remain missing.")
        d.d_input, d.white_fraction_input, d.powerlaw_fraction_input = params.d, params.phi_w, params.phi_pl
        d.sigma_drive_mm, d.warmup_days, d.seed = params.sigma_d_mm, int(params.warmup_days), int(seed)
        for i0 in range(0, len(li), batch_cells):
            sl = slice(i0, i0 + batch_cells)
            block = np.stack([simulate(1, n_days, params, rng=np.random.default_rng([seed, int(k)]))[0]
                              for k in range(i0, min(i0 + batch_cells, len(li)))])  # (n, T) mm
            for k, (a, b) in enumerate(zip(li[sl], lj[sl])):
                up[:, a, b] = (block[k] / 1000.0).astype(np.float32)
            print(f"[noise] {min(i0 + batch_cells, len(li))}/{len(li)} cells", flush=True)
    tmp.rename(out)
    return out

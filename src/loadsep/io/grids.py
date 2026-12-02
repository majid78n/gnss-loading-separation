"""Reading the daily gridded sources (NetCDF, variable `up`, dims (time, lat, lon)).

Origin: `open_up`, `candidate_mask` and `read_cells` of the training notebook (section 4), generalised so that any
regular lat/lon grid can be used: the thesis code asserted the fixed 1-degree grid; here the grid of the first
file is taken as reference and every other file must match it exactly.
"""
from __future__ import annotations

from pathlib import Path

import netCDF4
import numpy as np

from ..constants import SOURCES

_UNIT_TO_M = {"m": 1.0, "metre": 1.0, "metres": 1.0, "meter": 1.0, "meters": 1.0,
              "mm": 1e-3, "millimetre": 1e-3, "millimetres": 1e-3, "millimeter": 1e-3, "millimeters": 1e-3}


def open_up(path, variable: str = "up"):
    """Open a grid file. Returns (dataset, variable, scale to metres).
    Falls back to the variable `noise` if `variable` is absent (older noise files)."""
    ds = netCDF4.Dataset(path)
    name = variable if variable in ds.variables else "noise"
    v = ds[name]
    unit = str(getattr(v, "units", getattr(ds, "noise_unit", "m"))).strip().lower()
    if unit not in _UNIT_TO_M:
        ds.close()
        raise ValueError(f"{path}: cannot interpret unit '{unit}' (expected m or mm)")
    return ds, v, _UNIT_TO_M[unit]


def read_grid(path):
    """lat, lon (cell centres) of a grid file."""
    with netCDF4.Dataset(path) as ds:
        return np.asarray(ds["lat"][:], float), np.asarray(ds["lon"][:], float)


def source_paths(data_cfg) -> dict:
    """source -> Path, checked for existence."""
    d = Path(data_cfg.data_dir)
    paths = {s: d / data_cfg.files[s] for s in SOURCES}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError("missing grid file(s): " + ", ".join(missing))
    return paths


def check_same_grid(paths: dict):
    """All files must share the same lat/lon; returns (lat, lon)."""
    ref = None
    for s, p in paths.items():
        lat, lon = read_grid(p)
        if ref is None:
            ref = (lat, lon)
        elif not (np.allclose(lat, ref[0]) and np.allclose(lon, ref[1])):
            raise ValueError(f"grid of {p} differs from the grid of the first source")
    return ref


def candidate_mask(paths: dict, variable: str = "up", hydl_const_days: int = 365):
    """Cells usable for the closed-loop experiment (thesis Sect. 2.1):
      * every source finite on the first day;
      * the noise file's `generated` flag equals 1 (if the file has that variable);
      * HYDL not constant over its first `hydl_const_days` days (std > 1e-9 m).
    Returns a boolean (n_lat, n_lon) array."""
    valid = None
    for s in SOURCES:
        ds, v, _ = open_up(paths[s], variable)
        first = np.isfinite(np.ma.filled(v[0], np.nan))
        valid = first if valid is None else valid & first
        if s == "Noise" and "generated" in ds.variables:
            valid &= np.ma.filled(ds["generated"][:], 0) == 1
        ds.close()
    ds, v, _ = open_up(paths["HYDL"], variable)
    valid &= np.ma.filled(v[:hydl_const_days], np.nan).std(0) > 1e-9
    ds.close()
    return valid


def read_cells(paths: dict, li, lj, variable: str = "up", block: int = 512, verbose: bool = True):
    """Series of the cells (li[k], lj[k]) for all four sources: float32 array (n, 4, L) in metres."""
    out = None
    for j, s in enumerate(SOURCES):
        ds, v, scale = open_up(paths[s], variable)
        L = v.shape[0]
        if out is None:
            out = np.empty((len(li), len(SOURCES), L), np.float32)
        elif L != out.shape[-1]:
            ds.close()
            raise ValueError(f"{paths[s]} has {L} days, expected {out.shape[-1]}")
        for t0 in range(0, L, block):
            blk = np.ma.filled(v[t0:t0 + block], np.nan).astype(np.float32)
            out[:, j, t0:t0 + blk.shape[0]] = blk[:, li, lj].T * scale
        ds.close()
        if verbose:
            print(f"[data] read {Path(paths[s]).name}")
    return out

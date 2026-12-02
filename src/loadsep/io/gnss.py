"""Readers for GNSS vertical position series.

Every reader returns a pandas DataFrame with columns `date` (daily, normalised) and `up_mm`.
Supported:
  * generic CSV (your own data)                       read_csv_series
  * IGS combined daily positions (<STA>_igs.plh, IGN)  read_igs_plh       (as used in the thesis, Sect. 1.2)
  * NGL tenv3 (geodesy.unr.edu)                       read_tenv3
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..constants import MJD_EPOCH

PLH_COLUMNS = ["week", "d", "mjd", "epoch", "lat", "lon", "h", "slat", "slon", "sh", "c1", "c2", "c3"]


def _from_mjd(mjd) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(MJD_EPOCH + pd.to_timedelta(np.floor(np.asarray(mjd, float)), unit="D")).normalize()


def read_csv_series(path, date_col: str = "date", value_col: str = "up_mm", scale_to_mm: float = 1.0):
    """Generic CSV with a date column and a vertical column. Use scale_to_mm=1000 if the values are in metres."""
    df = pd.read_csv(path, usecols=[date_col, value_col])
    out = pd.DataFrame({"date": pd.to_datetime(df[date_col]).dt.normalize(),
                        "up_mm": df[value_col].astype(float) * scale_to_mm})
    return out.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)


def read_igs_plh(path):
    """IGS Reference Frame Coordinator combined daily positions (ftp://igs-rf.ign.fr/pub/crd/<STA>_igs.plh).
    Up = ellipsoidal height h (m) -> mm. Also returns the median latitude/longitude of the file.
    Origin: `preprocess` of run_igs_real_gnss.py (reading part)."""
    a = pd.read_csv(path, sep=r"\s+", header=None, names=PLH_COLUMNS)
    a = a.sort_values("mjd").drop_duplicates("mjd")
    out = pd.DataFrame({"date": _from_mjd(a.mjd.values), "up_mm": a.h.values.astype(float) * 1000.0})
    lat = float(a.lat.median()) if len(a) else np.nan
    lon = float(((a.lon.median() + 180) % 360) - 180) if len(a) else np.nan
    return out.reset_index(drop=True), lat, lon


def read_tenv3(path):
    """NGL .tenv3: up = u0(m) + ____up(m) -> mm; date from the MJD column (column 4)."""
    a = pd.read_csv(path, sep=r"\s+", skiprows=1, header=None)
    mjd, u0, up = a.iloc[:, 3].values, a.iloc[:, 11].values, a.iloc[:, 12].values
    out = pd.DataFrame({"date": _from_mjd(mjd), "up_mm": (u0 + up) * 1000.0})
    return out.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)

"""Reader for EOST Loading Service station series (http://loading.u-strasbg.fr, CC BY 4.0).

File format: whitespace separated, no header: MJD, North, East, Up (mm). The Up column is used; MJD (noon values)
is floored to the calendar day. Some stations have several files (different DOMES numbers); `best_eost` picks the
one with the largest overlap with the wanted days.

References used in the thesis (centre-of-figure frame): HYDL MERRA2_hyd_daily; NTAL ERA5_IB_daily; NTOL ECCO2.
Origin: `load_eost_up` and `best_eost` of
thesis_reproduction/07_real_gnss_application/ngl/compare_ntal_ntol_eost_134.py.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..constants import MJD_EPOCH


def load_eost_up(path) -> pd.Series:
    a = pd.read_csv(path, sep=r"\s+", header=None, names=["mjd", "N", "E", "U"])
    d = (MJD_EPOCH + pd.to_timedelta(np.floor(a["mjd"].values), unit="D")).normalize()
    s = pd.Series(a["U"].values, index=d)
    return s[~s.index.duplicated(keep="last")]


def best_eost(station: str, folder, pattern: str, want) -> tuple:
    """pattern uses {s} for the station ID, e.g. '{s}_*_NEU_daily.merra2'. Returns (series or None, file name)."""
    best, best_n, used = None, -1, None
    for f in sorted(Path(folder).glob(pattern.format(s=station))):
        s = load_eost_up(f)
        n = int(s.index.isin(want).sum())
        if n > best_n:
            best, best_n, used = s, n, f.name
    return best, used

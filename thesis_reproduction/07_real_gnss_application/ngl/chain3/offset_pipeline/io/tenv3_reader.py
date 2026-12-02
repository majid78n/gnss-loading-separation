r"""
Raw NGL tenv3 reader.

Responsibility of this module: turn one raw ``<SITE>.tenv3`` file into a
faithful in-memory table of the ORIGINAL NGL observations, with the true
metre-level East/North/Up reconstructed (tenv3 stores each coordinate as
an integer reference metre + a fractional part: value_m = ref + frac,
reconstructed per-row -- never cached per-file, because ~1.4% of stations
have the reference reset mid-file).

This module does not resample, gap-fill, flag outliers, or drop any row
that is structurally readable. It is the "ORIGINAL NGL DATA" layer.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import MJD_EPOCH, RAW_TENV3_DIR, TENV3_COLUMNS, TENV3_N_FIELDS

_EPOCH = date.fromisoformat(MJD_EPOCH)


def mjd_to_date(mjd: int) -> date:
    """Modified Julian Date (integer day) -> calendar date."""
    return _EPOCH + timedelta(days=int(mjd))


def date_to_mjd(d: date) -> int:
    """Calendar date -> Modified Julian Date (integer day)."""
    return (d - _EPOCH).days


@dataclass(frozen=True)
class RawReadReport:
    """Bookkeeping about what was found while reading one raw file --
    nothing here causes rows to be dropped; it is reported, not acted on
    silently."""
    station: str
    path: Path
    n_lines_read: int
    n_bad_field_count: int
    n_duplicate_mjd: int
    n_out_of_order: int
    n_non_finite_reconstructed: int


def _station_path(station: str) -> Path:
    return RAW_TENV3_DIR / f"{station.upper()}.tenv3"


def read_tenv3_raw(station: str) -> tuple[pd.DataFrame, RawReadReport]:
    """Read one station's raw tenv3 file.

    Returns
    -------
    df : DataFrame, one row per ORIGINAL raw observation, sorted by mjd,
        with columns: station, mjd, date, decimal_year,
        east_m, north_m, up_m, sig_e_m, sig_n_m, sig_u_m,
        latitude_deg, longitude_deg, height_m, is_duplicate_mjd.
        Every raw row that parses is kept (including duplicate MJDs,
        flagged not dropped) -- this is the ORIGINAL data layer and must
        not lose information silently.
    report : RawReadReport
        Counts of anything structurally notable (bad field count,
        duplicate/out-of-order MJD, non-finite reconstruction). Corpus-wide
        Phase00 scanning found these to be ~0 for this corpus, but a
        per-station reader must not silently assume that holds forever.

    Raises
    ------
    FileNotFoundError if the station has no tenv3 file.
    """
    path = _station_path(station)
    if not path.exists():
        raise FileNotFoundError(f"No tenv3 file for station '{station}': {path}")

    rows = []
    n_lines_read = 0
    n_bad_field_count = 0
    with open(path) as f:
        header_seen = False
        for line in f:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "site" and not header_seen:
                header_seen = True
                continue
            if len(parts) != TENV3_N_FIELDS:
                n_bad_field_count += 1
                continue
            n_lines_read += 1
            rows.append(parts)

    if not rows:
        raise ValueError(f"Station '{station}': 0 parseable data rows in {path}")

    raw = pd.DataFrame(rows, columns=TENV3_COLUMNS)
    # Numeric columns only (site/yymmmdd stay as-parsed strings)
    numeric_cols = [c for c in TENV3_COLUMNS if c not in ("site", "yymmmdd")]
    for c in numeric_cols:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")

    # Reconstruct true metre-level coordinates PER ROW (not per file --
    # reference values can reset mid-file).
    east_m = raw["e0"] + raw["east_frac"]
    north_m = raw["n0"] + raw["north_frac"]
    up_m = raw["u0"] + raw["up_frac"]

    mjd = raw["mjd"].round().astype("Int64")

    out_of_order = int((mjd.to_numpy()[1:] < mjd.to_numpy()[:-1]).sum())

    df = pd.DataFrame({
        "station": station.upper(),
        "mjd": mjd,
        "decimal_year": raw["decimal_year"],
        "east_m": east_m,
        "north_m": north_m,
        "up_m": up_m,
        "sig_e_m": raw["sig_e"],
        "sig_n_m": raw["sig_n"],
        "sig_u_m": raw["sig_u"],
        "latitude_deg": raw["latitude_deg"],
        "longitude_deg": raw["longitude_deg"],
        "height_m": raw["height_m"],
    })

    # Sort chronologically (a small number of NGL files are not strictly
    # ordered) -- this reorders rows, it does not change any value.
    df = df.sort_values("mjd", kind="mergesort").reset_index(drop=True)

    dup_mask = df["mjd"].duplicated(keep=False)
    df["is_duplicate_mjd"] = dup_mask
    n_duplicate_mjd = int(df["mjd"].duplicated(keep="first").sum())

    n_non_finite = int(
        (~np.isfinite(df["east_m"])).sum()
        + (~np.isfinite(df["north_m"])).sum()
        + (~np.isfinite(df["up_m"])).sum()
    )

    df["date"] = [mjd_to_date(m) if pd.notna(m) else pd.NaT for m in df["mjd"]]

    report = RawReadReport(
        station=station.upper(),
        path=path,
        n_lines_read=n_lines_read,
        n_bad_field_count=n_bad_field_count,
        n_duplicate_mjd=n_duplicate_mjd,
        n_out_of_order=out_of_order,
        n_non_finite_reconstructed=n_non_finite,
    )
    return df, report

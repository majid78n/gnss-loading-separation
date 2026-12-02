"""
Internal data representation for one station/component.

Three conceptual layers, kept as three distinct objects (never collapsed
into one mutated table):

1. ORIGINAL NGL DATA        -> ComponentSeries        (this module)
2. PREPROCESSED DATA (Phase 1 output) -> RegularDailySeries (this module)
3. FUTURE FILTERED/DETECTED DATA      -> not implemented yet (Phase 2+;
   will be a separate object again, e.g. DetectionResult, built FROM a
   RegularDailySeries without mutating it).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import VALID_COMPONENTS

# tenv3 stores metres; the paper-facing series is expressed in millimetres
# (standard convention in this project and in the GNSS offset-detection
# literature), always relative to the component's own first valid value
# so absolute NGL reference offsets don't dominate plots/units.
UNITS = "mm"


@dataclass(frozen=True)
class ComponentSeries:
    """ORIGINAL NGL DATA for one station + one component (east/north/up).

    Every field here is derived only by selecting/renaming columns already
    present in the raw tenv3 reconstruction -- no value is modified,
    filtered, interpolated, or dropped for being an outlier. Rows with a
    duplicate MJD are kept (flagged), consistent with "preserve the
    original observation values."
    """
    station: str
    component: str  # one of VALID_COMPONENTS
    mjd: np.ndarray          # int, one per ORIGINAL row, ascending (dupes allowed)
    date: np.ndarray         # datetime64[ns], aligned with mjd
    decimal_year: np.ndarray
    value_m: np.ndarray       # true reconstructed coordinate, metres, AS-IS
    sigma_m: np.ndarray        # formal uncertainty, metres, AS-IS
    is_duplicate_mjd: np.ndarray  # bool, True for every row sharing an mjd
    is_finite: np.ndarray      # bool, False if value_m/sigma_m is NaN/Inf
    source_path: str

    def __post_init__(self):
        if self.component not in VALID_COMPONENTS:
            raise ValueError(f"component must be one of {VALID_COMPONENTS}, got {self.component!r}")
        n = len(self.mjd)
        for name in ("date", "decimal_year", "value_m", "sigma_m",
                     "is_duplicate_mjd", "is_finite"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"length mismatch: mjd has {n}, {name} has {len(getattr(self, name))}")

    @property
    def n_observations(self) -> int:
        """Count of ORIGINAL rows, duplicates included."""
        return len(self.mjd)

    @property
    def n_finite(self) -> int:
        return int(self.is_finite.sum())

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({
            "station": self.station,
            "component": self.component,
            "mjd": self.mjd,
            "date": self.date,
            "decimal_year": self.decimal_year,
            "value_m": self.value_m,
            "sigma_m": self.sigma_m,
            "is_duplicate_mjd": self.is_duplicate_mjd,
            "is_finite": self.is_finite,
        })


@dataclass(frozen=True)
class RegularDailySeries:
    """PREPROCESSED DATA (Phase 1 output): ComponentSeries reindexed onto a
    continuous, gap-explicit daily calendar. This is the shape the paper's
    method (and every later phase) should consume as input.

    Built from a ComponentSeries WITHOUT modifying it -- this object is
    additive: it adds a `valid`/`missing` flag and a full daily time axis,
    it never interpolates, smooths, detrends, or removes an observation
    that exists in the original data (including any that look like
    outliers or offsets -- those are preserved for later phases).
    """
    station: str
    component: str
    mjd: np.ndarray            # int, one per calendar day, ascending, no gaps
    date: np.ndarray           # datetime64[ns]
    value_mm: np.ndarray         # float, NaN where missing/invalid; else original value (mm, demeaned)
    sigma_mm: np.ndarray          # float, NaN where missing/invalid
    valid: np.ndarray           # bool: True <=> an ORIGINAL finite observation exists this day
    source: np.ndarray          # object/str per day: "observed" | "gap" | "invalid_original" | "duplicate_kept_first"
    reference_value_m: float     # the ComponentSeries value subtracted before converting to mm
    original: ComponentSeries    # the untouched layer this was built from (kept attached, not merged)
    sampling: "SamplingInfo"

    @property
    def n_days(self) -> int:
        return len(self.mjd)

    @property
    def n_valid(self) -> int:
        return int(self.valid.sum())

    @property
    def n_missing(self) -> int:
        return self.n_days - self.n_valid

    @property
    def fraction_missing(self) -> float:
        return self.n_missing / self.n_days if self.n_days else float("nan")

    def to_frame(self) -> pd.DataFrame:
        """The Phase-1 tidy representation: time / value / station /
        component / valid flag, adapted with the extra bookkeeping columns
        this project's later phases (and audits) will need."""
        return pd.DataFrame({
            "station": self.station,
            "component": self.component,
            "mjd": self.mjd,
            "date": self.date,
            "value_mm": self.value_mm,
            "sigma_mm": self.sigma_mm,
            "valid": self.valid,
            "missing": ~self.valid,
            "source": self.source,
        })


@dataclass(frozen=True)
class SamplingInfo:
    """Diagnostics about how regular/gappy the ORIGINAL sampling actually
    is -- computed BEFORE deciding to build a daily grid, so that decision
    is justified from the data rather than assumed."""
    station: str
    component: str
    n_original_obs: int
    n_finite_obs: int
    n_duplicate_mjd_dropped: int
    first_date: "pd.Timestamp"
    last_date: "pd.Timestamp"
    span_days: int
    min_spacing_days: int
    median_spacing_days: float
    max_spacing_days: int
    n_sub_daily_dupes: int          # >1 finite obs sharing one mjd
    regular_daily_grid_appropriate: bool
    reason: str

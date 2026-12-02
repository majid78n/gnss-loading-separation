r"""
Phase 2: linear-trend fitting and the paper's normalization step, exactly
as defined in Arias-Gallegos, Koivula & Nordman (2026), "A hybrid method
for accurate offset detection in GNSS time series".

The paper's input is pairs (t_i, y_i). It fits a linear trend by
ordinary least squares:

    t_lin(t) = m * t + b

and defines the detrended series as the RATIO

    v_i = y_i / t_lin(t_i)

======================================================================
FLAGGED METHODOLOGICAL NOTE -- read before using this module
======================================================================
This is implemented EXACTLY as stated above (division), NOT replaced
with the conventional subtraction v_i = y_i - t_lin(t_i), per explicit
instruction. It is flagged here, in the module output metadata, and in
the chat report, because:

  1. Division by a linear trend is numerically SINGULAR wherever the
     fitted line t_lin(t) crosses (or nearly crosses) zero within the
     observed time span. For a GNSS displacement series expressed
     relative to its own first observation (this project's Phase-1
     convention -- y_i starts near 0 mm), the fitted trend line is
     very likely to pass close to zero somewhere inside the series,
     which is exactly where v_i blows up or is undefined. This is a
     structural property of the equation as given, not a bug in this
     implementation.
  2. It is a different mathematical object from standard GNSS
     "detrending" (subtracting the trend, leaving a residual in the
     same physical units, mm). y_i / t_lin(t_i) is a ratio: its output
     is only meaningfully unit-consistent if both numerator and
     denominator share units (they do here, mm/mm), but the resulting
     quantity is not a displacement residual -- it is a dimensionless
     ratio that diverges near t_lin(t_i) = 0 and is highly sensitive to
     the (essentially arbitrary) choice of where y_i's zero level sits.

This module does not correct, reinterpret, or silently substitute the
equation. It implements it precisely and handles the singular case
explicitly (NaN + a `singular_trend` flag), never by fabricating a
clipped or otherwise invented value.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .series import RegularDailySeries

# Trend values with |t_lin(t_i)| below this (in mm, matching y's units)
# are treated as numerically singular for the division step. This is a
# numerical-safety floor only -- it does not change the equation, it
# only prevents silently returning +-inf or a nonsense huge finite
# number for a division that is, physically, by ~zero.
DEFAULT_EPS_MM = 1e-6


def to_decimal_year(dates: np.ndarray) -> np.ndarray:
    """datetime64[ns] array -> decimal year (e.g. 2009-06-11 -> 2009.443...).

    Used as t_i ("the actual NGL observation times"). This mirrors the
    decimal-year convention tenv3 itself uses in its own `yyyy.yyyy`
    column, computed here directly from the calendar date already
    carried by the internal representation (so Phase 2 does not need to
    re-read the raw file).
    """
    ts = pd.DatetimeIndex(dates)
    year_start = pd.DatetimeIndex(ts.year.astype(str) + "-01-01")
    next_year_start = pd.DatetimeIndex((ts.year + 1).astype(str) + "-01-01")
    year_length = (next_year_start - year_start).total_seconds()
    elapsed = (ts - year_start).total_seconds()
    return ts.year.to_numpy(dtype=float) + (elapsed / year_length)


@dataclass(frozen=True)
class LinearTrendFit:
    """Ordinary-least-squares fit of t_lin(t) = m*t + b to (t_i, y_i)."""
    station: str
    component: str
    slope_m: float       # units: y_units per t_units (mm/year)
    intercept_b: float    # units: y_units (mm) -- value of t_lin at t=0 (year 0), a large extrapolation, see note below
    t_units: str
    y_units: str
    n_points_used: int


def fit_linear_trend(t: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Ordinary least squares fit of a straight line to (t_i, y_i).

    Standalone numeric core (station/component-agnostic) so it can be
    unit-tested independently of the NGL data pipeline:

        m, b = fit_linear_trend(t, y)

    Returns (m, b) such that the fitted line is  t_lin(t) = m*t + b,
    minimizing sum((y_i - (m*t_i + b))**2). Uses the standard closed-form
    OLS solution (not np.polyfit, so the arithmetic is transparent and
    directly testable against hand-computed examples).

    NaNs/Infs in either array are rejected (caller's responsibility to
    pass only finite, actual-observation pairs -- this function does not
    silently drop rows, it raises, so a caller cannot accidentally fit a
    trend to gap-filled data without noticing).
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    if t.shape != y.shape:
        raise ValueError(f"t and y must have the same shape, got {t.shape} vs {y.shape}")
    if t.ndim != 1:
        raise ValueError("t and y must be 1-D")
    n = t.size
    if n < 2:
        raise ValueError(f"need at least 2 points to fit a line, got {n}")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(y))):
        raise ValueError("t and y must be finite (no NaN/Inf) -- filter to actual observations before fitting")

    t_bar = t.mean()
    y_bar = y.mean()
    t_dev = t - t_bar
    denom = np.sum(t_dev ** 2)
    if denom == 0.0:
        raise ValueError("all t_i are identical -- slope is undefined (zero time variance)")
    m = float(np.sum(t_dev * (y - y_bar)) / denom)
    b = float(y_bar - m * t_bar)
    return m, b


@dataclass(frozen=True)
class DetrendResult:
    """PHASE 2 output for one station/component: the paper's linear-trend
    fit and division-based normalization, applied to Phase 1's actual
    (non-gap) observations. Original y_i values are preserved unchanged
    alongside the fitted trend and v_i -- nothing here overwrites Phase 1
    output."""
    station: str
    component: str
    mjd: np.ndarray            # actual NGL observation days only (no gap rows)
    date: np.ndarray
    t_years: np.ndarray          # t_i, decimal year -- fit input
    y_original_mm: np.ndarray     # y_i, PRESERVED, identical to Phase-1 value_mm at these days
    trend_mm: np.ndarray           # t_lin(t_i) = m*t_i + b, evaluated at each t_i
    v_normalized: np.ndarray        # paper's v_i = y_i / t_lin(t_i); NaN where singular_trend
    singular_trend: np.ndarray       # bool: True where |trend_mm| < eps_mm (division treated as singular)
    residual_mm: np.ndarray          # CONVENTIONAL detrend, y_i - t_lin(t_i), mm -- NOT the paper's
                                       # equation; included only as a well-behaved, side-by-side
                                       # comparison series (see module docstring). Always finite,
                                       # never singular, since it involves no division.
    fit: LinearTrendFit
    eps_mm: float

    @property
    def n_singular(self) -> int:
        return int(self.singular_trend.sum())

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({
            "station": self.station,
            "component": self.component,
            "mjd": self.mjd,
            "date": self.date,
            "t_years": self.t_years,
            "y_original_mm": self.y_original_mm,
            "trend_mm": self.trend_mm,
            "v_normalized": self.v_normalized,
            "singular_trend": self.singular_trend,
            "residual_mm": self.residual_mm,
        })


def compute_paper_normalization(
    t: np.ndarray, y: np.ndarray, m: float, b: float, eps_mm: float = DEFAULT_EPS_MM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate t_lin(t_i) = m*t_i + b and the paper's v_i = y_i / t_lin(t_i).

    Returns (trend, v, singular_mask). Where |trend| < eps_mm, v is set to
    NaN and singular_mask is True -- the division is not performed there
    (avoids inf / float overflow), and this is reported, not hidden.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    trend = m * t + b
    singular = np.abs(trend) < eps_mm
    with np.errstate(divide="ignore", invalid="ignore"):
        v = y / trend
    v = np.where(singular, np.nan, v)
    return trend, v, singular


def compute_conventional_residual(y: np.ndarray, trend: np.ndarray) -> np.ndarray:
    """CONVENTIONAL (NOT the paper's) detrended series: r_i = y_i - t_lin(t_i).

    Provided purely as a well-behaved, side-by-side comparison against
    the paper's division-based v_i -- e.g. to see the offsets/steps that
    are actually present in the data without the numerical distortion
    the division introduces near a trend zero-crossing (see the
    "Flagged methodological note" in the project README and this
    module's docstring). This is a diagnostic addition; it does not
    replace, override, or get used in place of v_normalized anywhere in
    this pipeline.
    """
    y = np.asarray(y, dtype=float)
    trend = np.asarray(trend, dtype=float)
    return y - trend


def detrend_regular_daily(
    regular: RegularDailySeries, eps_mm: float = DEFAULT_EPS_MM,
) -> DetrendResult:
    """Phase 2 entry point: fit the linear trend and apply the paper's
    normalization to one station/component, using Phase 1's preprocessed
    daily series as input.

    Only ACTUAL observations (regular.valid == True, i.e. real NGL
    epochs, never the explicit gap days Phase 1 introduced) are used as
    the (t_i, y_i) pairs, per requirement 2 ("use the actual NGL
    observation times") -- gap days carry no observation and must not be
    fitted or normalized.
    """
    valid = regular.valid
    if valid.sum() < 2:
        raise ValueError(
            f"{regular.station}/{regular.component}: fewer than 2 valid "
            f"observations, cannot fit a trend."
        )

    mjd = regular.mjd[valid]
    date = regular.date[valid]
    y = regular.value_mm[valid]
    t = to_decimal_year(date)

    m, b = fit_linear_trend(t, y)
    trend, v, singular = compute_paper_normalization(t, y, m, b, eps_mm=eps_mm)
    residual = compute_conventional_residual(y, trend)

    fit = LinearTrendFit(
        station=regular.station,
        component=regular.component,
        slope_m=m,
        intercept_b=b,
        t_units="decimal year",
        y_units="mm (relative to first Phase-1 observation)",
        n_points_used=int(valid.sum()),
    )

    return DetrendResult(
        station=regular.station,
        component=regular.component,
        mjd=mjd,
        date=date,
        t_years=t,
        y_original_mm=y,
        trend_mm=trend,
        v_normalized=v,
        singular_trend=singular,
        residual_mm=residual,
        fit=fit,
        eps_mm=eps_mm,
    )

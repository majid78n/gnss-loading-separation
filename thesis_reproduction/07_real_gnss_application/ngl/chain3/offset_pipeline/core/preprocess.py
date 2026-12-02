"""
Phase 1: build the clean, reproducible, gap-explicit input representation
for the paper's offset-detection method, from raw NGL tenv3 data.

Pipeline of pure functions (no hidden state, each step auditable):

    load_component_series()   raw tenv3 file -> ComponentSeries   (ORIGINAL)
    assess_sampling()         ComponentSeries -> SamplingInfo     (diagnostics only)
    build_regular_daily()     ComponentSeries -> RegularDailySeries (PREPROCESSED)

Explicitly NOT done here (deferred to later phases, per the paper's
methodology, not reimplemented ad hoc): detrending, bilateral filtering,
PELT change-point search, offset correction, moving averages/smoothing,
outlier removal.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import COMPONENT_COLUMNS
from ..io.tenv3_reader import date_to_mjd, mjd_to_date, read_tenv3_raw
from .series import ComponentSeries, RegularDailySeries, SamplingInfo

_VALUE_COL = {"east": "east_m", "north": "north_m", "up": "up_m"}
_SIGMA_COL = {"east": "sig_e_m", "north": "sig_n_m", "up": "sig_u_m"}


def load_component_series(station: str, component: str) -> ComponentSeries:
    """Load ORIGINAL NGL data for one station/component.

    Reads the raw tenv3 file once, keeps every structurally parseable row
    (duplicates flagged, not dropped), and does not alter any value.
    """
    if component not in COMPONENT_COLUMNS:
        raise ValueError(f"component must be one of {tuple(COMPONENT_COLUMNS)}, got {component!r}")

    raw_df, report = read_tenv3_raw(station)

    value_m = raw_df[_VALUE_COL[component]].to_numpy(dtype=float)
    sigma_m = raw_df[_SIGMA_COL[component]].to_numpy(dtype=float)
    is_finite = np.isfinite(value_m) & np.isfinite(sigma_m)

    series = ComponentSeries(
        station=report.station,
        component=component,
        mjd=raw_df["mjd"].to_numpy(dtype="int64"),
        date=pd.to_datetime(raw_df["date"]).to_numpy(),
        decimal_year=raw_df["decimal_year"].to_numpy(dtype=float),
        value_m=value_m,
        sigma_m=sigma_m,
        is_duplicate_mjd=raw_df["is_duplicate_mjd"].to_numpy(dtype=bool),
        is_finite=is_finite,
        source_path=str(report.path),
    )
    return series


def assess_sampling(series: ComponentSeries) -> SamplingInfo:
    """Characterize the ORIGINAL sampling before deciding whether a
    regular daily grid is an appropriate representation. This is a
    diagnostic step, not a transformation."""
    # Use one representative row per mjd (first occurrence) purely to
    # measure day-to-day spacing; the ComponentSeries itself is untouched.
    df = pd.DataFrame({"mjd": series.mjd, "finite": series.is_finite})
    finite_df = df[df["finite"]]
    dedup = finite_df.drop_duplicates(subset="mjd", keep="first")
    n_sub_daily_dupes = int(finite_df.duplicated(subset="mjd", keep=False).sum())
    n_duplicate_mjd_dropped = int(len(finite_df) - len(dedup))

    mjd_sorted = np.sort(dedup["mjd"].to_numpy())
    if len(mjd_sorted) < 2:
        raise ValueError(
            f"{series.station}/{series.component}: fewer than 2 finite "
            f"observations, cannot assess sampling."
        )

    spacings = np.diff(mjd_sorted)
    min_spacing = int(spacings.min())
    median_spacing = float(np.median(spacings))
    max_spacing = int(spacings.max())
    span_days = int(mjd_sorted[-1] - mjd_sorted[0])

    # A daily grid is appropriate iff the underlying solutions are truly
    # daily (min spacing >= 1 day -- i.e. never more than one finite
    # observation per calendar day) and most days are single-observation
    # (guards against, e.g., sub-daily/hourly files being mistaken for
    # daily ones). This corpus was verified corpus-wide (Phase00) to be
    # exactly this shape, but each station is still checked here rather
    # than assumed.
    appropriate = min_spacing >= 1 and n_sub_daily_dupes == 0
    if appropriate:
        reason = "min spacing >= 1 day and no sub-daily duplicate observations"
    elif n_sub_daily_dupes > 0:
        reason = f"{n_sub_daily_dupes} finite observations share a calendar day (sub-daily data) -- daily grid not built"
    else:
        reason = f"minimum spacing {min_spacing} days (<1) -- unexpected, daily grid not built"

    first_ts = pd.Timestamp(mjd_to_date(int(mjd_sorted[0])))
    last_ts = pd.Timestamp(mjd_to_date(int(mjd_sorted[-1])))

    return SamplingInfo(
        station=series.station,
        component=series.component,
        n_original_obs=series.n_observations,
        n_finite_obs=series.n_finite,
        n_duplicate_mjd_dropped=n_duplicate_mjd_dropped,
        first_date=first_ts,
        last_date=last_ts,
        span_days=span_days,
        min_spacing_days=min_spacing,
        median_spacing_days=median_spacing,
        max_spacing_days=max_spacing,
        n_sub_daily_dupes=n_sub_daily_dupes,
        regular_daily_grid_appropriate=appropriate,
        reason=reason,
    )


def build_regular_daily(series: ComponentSeries, sampling: SamplingInfo | None = None) -> RegularDailySeries:
    """PREPROCESSED DATA: reindex a ComponentSeries onto a continuous daily
    MJD axis spanning [first observed day, last observed day].

    - Days with no original row, or with a non-finite value/sigma, become
      explicit missing entries (value=NaN, valid=False) -- never
      interpolated, never dropped from the axis.
    - Days with >1 original row sharing an mjd use the first finite
      occurrence (rare in this corpus; flagged via `source`, and the full
      duplicate is still visible in `series.is_duplicate_mjd` on the
      attached ORIGINAL object).
    - No detrending, filtering, smoothing, or outlier removal happens here.
    - Values are converted metres -> millimetres and demeaned by the first
      finite observation only (a fixed additive constant, not a
      statistical operation) purely so plots/units are in the
      conventional GNSS mm-relative-to-start scale; the untouched
      ComponentSeries (in metres, absolute) remains attached as
      `.original` for anything needing the true value.
    """
    if sampling is None:
        sampling = assess_sampling(series)
    if not sampling.regular_daily_grid_appropriate:
        raise ValueError(
            f"{series.station}/{series.component}: regular daily grid not "
            f"appropriate for this station's actual sampling ({sampling.reason}). "
            f"Refusing to silently build one."
        )

    mjd0 = date_to_mjd(sampling.first_date.date())
    mjd1 = date_to_mjd(sampling.last_date.date())
    full_mjd = np.arange(mjd0, mjd1 + 1, dtype="int64")
    n_days = len(full_mjd)

    value_mm = np.full(n_days, np.nan, dtype=float)
    sigma_mm = np.full(n_days, np.nan, dtype=float)
    valid = np.zeros(n_days, dtype=bool)
    source = np.full(n_days, "gap", dtype=object)

    index_of_mjd = {int(m): i for i, m in enumerate(full_mjd)}

    reference_value_m = None
    seen_mjd_finite = set()
    for i in range(series.n_observations):
        m = int(series.mjd[i])
        if m not in index_of_mjd:
            continue  # cannot happen given mjd0/mjd1 bounds, defensive only
        idx = index_of_mjd[m]
        if not series.is_finite[i]:
            if source[idx] == "gap":
                source[idx] = "invalid_original"
            continue
        if m in seen_mjd_finite:
            continue  # keep first finite occurrence only; original still has all rows
        seen_mjd_finite.add(m)
        if reference_value_m is None:
            reference_value_m = float(series.value_m[i])
        value_mm[idx] = (series.value_m[i] - reference_value_m) * 1000.0
        sigma_mm[idx] = series.sigma_m[i] * 1000.0
        valid[idx] = True
        source[idx] = "duplicate_kept_first" if series.is_duplicate_mjd[i] else "observed"

    date_axis = pd.to_datetime([mjd_to_date(int(m)) for m in full_mjd]).to_numpy()

    return RegularDailySeries(
        station=series.station,
        component=series.component,
        mjd=full_mjd,
        date=date_axis,
        value_mm=value_mm,
        sigma_mm=sigma_mm,
        valid=valid,
        source=source,
        reference_value_m=reference_value_m,
        original=series,
        sampling=sampling,
    )

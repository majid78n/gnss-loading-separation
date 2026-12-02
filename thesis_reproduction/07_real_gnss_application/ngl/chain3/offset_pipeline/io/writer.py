"""
Phase 1 output writer.

Writes the PREPROCESSED layer (RegularDailySeries) to this project's own
outputs/ tree. Never writes into G:\\GNSS\\NGL_Data (raw data root) and
never mutates any input object -- pure serialization.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import PHASE1_DIR, PHASE2_DIR
from ..core.series import RegularDailySeries
from ..core.detrend import DetrendResult


def write_regular_daily(regular: RegularDailySeries, out_dir: Path | None = None) -> dict:
    """Write the Phase-1 preprocessed table (+ a metadata sidecar) for one
    station/component. Returns the dict of paths written.

    Table: <out_dir>/<STATION>/<STATION>_<component>_phase1.parquet
           (falls back to .csv if no parquet engine is available, so this
           never silently fails on a machine without pyarrow)
    Metadata: <out_dir>/<STATION>/<STATION>_<component>_phase1_meta.json
    """
    out_dir = Path(out_dir) if out_dir is not None else PHASE1_DIR
    station_dir = out_dir / regular.station
    station_dir.mkdir(parents=True, exist_ok=True)

    df = regular.to_frame()
    base = station_dir / f"{regular.station}_{regular.component}_phase1"
    try:
        table_path = base.with_suffix(".parquet")
        df.to_parquet(table_path, index=False)
    except ImportError:
        table_path = base.with_suffix(".csv")
        df.to_csv(table_path, index=False)

    meta = {
        "station": regular.station,
        "component": regular.component,
        "units": "mm, relative to first finite observation",
        "reference_value_m": regular.reference_value_m,
        "n_days_on_daily_axis": regular.n_days,
        "n_valid_observed": regular.n_valid,
        "n_missing": regular.n_missing,
        "fraction_missing": regular.fraction_missing,
        "first_date": str(regular.sampling.first_date.date()),
        "last_date": str(regular.sampling.last_date.date()),
        "sampling": {
            "n_original_obs": regular.sampling.n_original_obs,
            "n_finite_obs": regular.sampling.n_finite_obs,
            "n_duplicate_mjd_dropped": regular.sampling.n_duplicate_mjd_dropped,
            "min_spacing_days": regular.sampling.min_spacing_days,
            "median_spacing_days": regular.sampling.median_spacing_days,
            "max_spacing_days": regular.sampling.max_spacing_days,
            "n_sub_daily_dupes": regular.sampling.n_sub_daily_dupes,
            "regular_daily_grid_appropriate": regular.sampling.regular_daily_grid_appropriate,
            "reason": regular.sampling.reason,
        },
        "raw_source_file": regular.original.source_path,
        "processing_notes": [
            "Original tenv3 file was not modified or copied over.",
            "No detrending, filtering, smoothing, PELT, or offset correction applied.",
            "No outliers removed.",
            "Missing days represented explicitly (valid=False, value=NaN), not interpolated.",
        ],
    }
    meta_path = base.with_name(base.name + "_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2))

    return {"table": table_path, "meta": meta_path}


def write_detrend_result(result: DetrendResult, out_dir: Path | None = None) -> dict:
    """Write the Phase-2 (paper-equation detrend/normalization) table + a
    metadata sidecar for one station/component. Never overwrites Phase-1
    output -- writes under outputs/phase2/, a sibling tree."""
    out_dir = Path(out_dir) if out_dir is not None else PHASE2_DIR
    station_dir = out_dir / result.station
    station_dir.mkdir(parents=True, exist_ok=True)

    df = result.to_frame()
    base = station_dir / f"{result.station}_{result.component}_phase2"
    try:
        table_path = base.with_suffix(".parquet")
        df.to_parquet(table_path, index=False)
    except ImportError:
        table_path = base.with_suffix(".csv")
        df.to_csv(table_path, index=False)

    meta = {
        "station": result.station,
        "component": result.component,
        "equation": "v_i = y_i / t_lin(t_i), t_lin(t) = m*t + b  (paper-exact, DIVISION, not subtraction)",
        "flagged_note": (
            "This equation is dimensionally/numerically unusual for a GNSS "
            "displacement series -- it divides by a fitted line that can "
            "cross zero inside the observed time span, unlike the "
            "conventional subtractive detrending v_i = y_i - t_lin(t_i). "
            "Implemented exactly as published; not corrected. See "
            "offset_pipeline/core/detrend.py module docstring and the "
            "chat-facing Phase 2 report for full discussion."
        ),
        "t_units": result.fit.t_units,
        "y_units": result.fit.y_units,
        "slope_m": result.fit.slope_m,
        "intercept_b": result.fit.intercept_b,
        "n_points_used": result.fit.n_points_used,
        "eps_mm": result.eps_mm,
        "n_singular_trend_points": result.n_singular,
        "v_normalized_stats": {
            "min": float(np.nanmin(result.v_normalized)) if np.isfinite(result.v_normalized).any() else None,
            "max": float(np.nanmax(result.v_normalized)) if np.isfinite(result.v_normalized).any() else None,
            "mean": float(np.nanmean(result.v_normalized)) if np.isfinite(result.v_normalized).any() else None,
        },
        "residual_mm_stats_conventional_comparison_only": {
            "min": float(np.nanmin(result.residual_mm)),
            "max": float(np.nanmax(result.residual_mm)),
            "mean": float(np.nanmean(result.residual_mm)),
            "note": "y_i - t_lin(t_i); NOT the paper's equation, provided only for comparison.",
        },
        "processing_notes": [
            "Fitted only to actual NGL observation epochs (Phase-1 gap days excluded).",
            "y_original_mm is preserved unchanged from Phase 1 -- not overwritten.",
            "No bilateral filtering, PELT, or offset correction applied at this phase.",
            "No outliers removed; no smoothing applied.",
        ],
    }
    meta_path = base.with_name(base.name + "_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2))

    return {"table": table_path, "meta": meta_path}

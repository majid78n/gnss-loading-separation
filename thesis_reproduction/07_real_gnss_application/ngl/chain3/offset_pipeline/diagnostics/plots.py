"""
Phase 1 diagnostic plotting: show exactly what Phase 1 did and did not do
to one station/component -- original observations, explicit missing days,
the daily time axis, and units. No detrended/filtered/smoothed curve is
ever drawn here (those don't exist yet).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..core.detrend import DetrendResult
from ..core.series import RegularDailySeries


def plot_phase1_diagnostic(regular: RegularDailySeries, out_path: str | Path) -> Path:
    """One PNG per station/component showing:
      - original NGL observations (points, mm, demeaned)
      - missing days (shaded gap spans on the daily time axis)
      - the continuous daily time axis itself
      - units (mm) and reference value used for demeaning

    Reads only from the already-built RegularDailySeries (+ its attached
    untouched `.original` ComponentSeries) -- draws, does not compute.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dates = regular.date
    valid = regular.valid
    values = regular.value_mm

    fig, ax = plt.subplots(figsize=(12, 5))

    # --- shade missing (gap) spans across the full daily axis first, so
    # observations draw on top ---
    missing = ~valid
    if missing.any():
        edges = np.flatnonzero(np.diff(np.r_[0, missing.view(np.int8), 0]))
        starts, ends = edges[0::2], edges[1::2]  # end is exclusive
        for s, e in zip(starts, ends):
            ax.axvspan(dates[s], dates[min(e, len(dates) - 1)],
                       color="0.85", zorder=0,
                       label="missing (gap)" if s == starts[0] else None)

    # --- original observations ---
    ax.plot(dates[valid], values[valid], ".", color="tab:blue",
            markersize=3, zorder=2, label="original NGL observation")

    # --- flag any non-finite original rows that fell on a day now marked
    # invalid_original (distinct from an ordinary gap) ---
    invalid_original = regular.source == "invalid_original"
    if invalid_original.any():
        ax.plot(dates[invalid_original], np.zeros(invalid_original.sum()),
                "x", color="tab:red", zorder=3,
                label="invalid original value (non-finite)")

    n_valid = regular.n_valid
    n_missing = regular.n_missing
    frac_missing = regular.fraction_missing

    ax.set_title(
        f"{regular.station} -- {regular.component} component (Phase 1: raw + gap structure only)\n"
        f"{n_valid} observed / {n_missing} missing days "
        f"({frac_missing:.1%} missing), reference = first obs = "
        f"{regular.reference_value_m:.4f} m"
    )
    ax.set_xlabel("date (daily time axis, MJD-derived)")
    ax.set_ylabel("value (mm, relative to first observation)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_phase2_diagnostic(result: DetrendResult, out_path: str | Path) -> Path:
    """Phase 2 diagnostic: four stacked panels for one station/component.

      1. original NGL series y(t) (Phase-1 preserved values) + fitted
         linear trend t_lin(t) = m*t + b
      2. the paper-defined v_i = y_i / t_lin(t_i), with singular
         (|t_lin| ~ 0) points marked, not hidden
      3. t_lin(t_i) itself, with a zero line -- makes visually obvious
         where/why the division becomes numerically singular
      4. the CONVENTIONAL detrended series r_i = y_i - t_lin(t_i) --
         NOT the paper's equation, shown only as a well-behaved,
         side-by-side comparison (see detrend.py module docstring /
         README "flagged methodological note")

    Draws only from an already-computed DetrendResult -- no computation
    happens in this function.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    date = result.date
    y = result.y_original_mm
    trend = result.trend_mm
    v = result.v_normalized
    singular = result.singular_trend
    residual = result.residual_mm

    fig, axes = plt.subplots(4, 1, figsize=(12, 14), sharex=True)

    # Panel 1: original series + linear trend
    ax = axes[0]
    ax.plot(date, y, ".", color="tab:blue", markersize=3, label="original NGL series y(t) (Phase 1, mm)")
    ax.plot(date, trend, "-", color="tab:orange", linewidth=1.5,
            label=f"fitted trend t_lin(t) = m·t + b\n(m={result.fit.slope_m:.4f} mm/yr, b={result.fit.intercept_b:.2f} mm)")
    ax.set_ylabel("mm (relative to Phase-1 reference)")
    ax.set_title(f"{result.station} -- {result.component} component (Phase 2: paper-exact linear detrend/normalization)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 2: paper's v_i = y_i / t_lin(t_i)
    ax = axes[1]
    ax.plot(date[~singular], v[~singular], ".", color="tab:green", markersize=3,
            label="v_i = y_i / t_lin(t_i)  (paper equation, exact)")
    if singular.any():
        ax.plot(date[singular], np.zeros(singular.sum()), "x", color="tab:red", markersize=6,
                label=f"singular: |t_lin(t_i)| < {result.eps_mm:g} mm (n={result.n_singular})")
    ax.axhline(0, color="0.6", linewidth=0.8)
    ax.set_ylabel("v_i (dimensionless ratio)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 3: t_lin(t_i) itself, showing the zero crossing that makes
    # the division singular/unstable
    ax = axes[2]
    ax.plot(date, trend, "-", color="tab:orange", linewidth=1.2)
    ax.axhline(0, color="tab:red", linewidth=1, linestyle="--", label="t_lin = 0 (division singularity)")
    ax.set_ylabel("t_lin(t_i)  (mm)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 4: conventional (subtractive) detrended series -- comparison only
    ax = axes[3]
    ax.plot(date, residual, ".", color="tab:purple", markersize=3,
            label="r_i = y_i - t_lin(t_i)  (conventional detrend -- NOT the paper's equation, comparison only)")
    ax.axhline(0, color="0.6", linewidth=0.8)
    ax.set_ylabel("r_i (mm)")
    ax.set_xlabel("date (actual NGL observation epochs only)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path

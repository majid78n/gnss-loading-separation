r"""
Documented-offset correction from NGL's own steps.txt log -- Stage 1 of
the pipeline, applied BEFORE Version 3's blind (NOT-search) jump
detection (Stage 2).

NGL's steps.txt records WHEN a station had a logged equipment change
(antenna/receiver/radome/elevation-cutoff, code 1) or sat within an
earthquake's presumed-offset radius (code 2), but records NO OFFSET
MAGNITUDE for either -- NGL only logs that something MAY have happened,
never how large the resulting jump (if any) actually was.

METHOD -- ported unmodified in spirit from G:\GNSS\NGL_Data\
offset_fix_stations.py (the standalone Stage-2-of-two-stages script that
already does exactly this job for the separate GNSS_DeTrend/GNSS_OffsetFix
pipeline), not the Huber-RLM/leave-one-out-Delta-BIC approach this module
used previously:

    d(t) = intercept + sum_i step_i * H(t - tau_i) + noise

-- intercept and Heaviside step terms ONLY, deliberately no trend and no
seasonal (sin/cos) terms in the design matrix, fit by iterative MAD-
trimmed ordinary least squares (k=4.0, max 8 iterations), exactly as in
offset_fix_stations.py. EVERY documented, non-degenerate, non-duplicate
step in a station's span is corrected unconditionally -- there is no
significance test / confirm-or-reject step here (offset_fix_stations.py
has none either): a logged date is trusted as given, once collinearity
and duplicate-column issues are resolved.

This is an EXACT mirror, not an adaptation for un-detrended input: unlike
offset_fix_stations.py's input (already trend-removed by a prior stage),
this module runs on RAW, un-detrended data, so any real secular trend
acts as extra "noise" the robust MAD trim has to tolerate, and the
intercept absorbs whatever the trend happens to average out to over the
fitted span -- accepted here to match the requested method exactly,
carried over from the original script's own accepted tradeoff of leaving
seasonal content in the robust-fit residual.

Confirmed corrections are subtracted (intercept term included) and the
result is what Version 3's own NOT-based search (Stage 2,
run_batch_ngl_precorrected.py) then runs on.
"""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from offset_pipeline.config import NGL_STEPS_TXT
from offset_pipeline.core import to_decimal_year

K_MAD = 4.0
MAX_ITER = 8


@dataclass(frozen=True)
class LoggedEvent:
    date: _dt.date
    code: int                       # 1 = equipment change, 2 = earthquake
    description: str


@dataclass(frozen=True)
class OffsetDecision:
    event: LoggedEvent
    step_decyr: float
    estimated_jump_mm: float
    applied: bool
    reason: str                     # "" if applied; else why it was dropped


def parse_steps_for_station(station: str, steps_path: Path | None = None) -> list[LoggedEvent]:
    """All steps.txt rows for this station code (exact 4-character match,
    NGL's own convention). Type-1 rows carry a free-text description;
    type-2 (earthquake) rows are reformatted into one summary string
    (event id / magnitude / distance / threshold), since steps.txt has
    no separate description field for them. Any row that doesn't parse
    cleanly is skipped rather than aborting the whole file."""
    steps_path = Path(steps_path) if steps_path is not None else NGL_STEPS_TXT
    events: list[LoggedEvent] = []
    for line in steps_path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 3 or parts[0] != station:
            continue
        try:
            date = _dt.datetime.strptime(parts[1], "%y%b%d").date()
            code = int(parts[2])
        except ValueError:
            continue
        if code == 1:
            description = " ".join(parts[3:]) or "equipment_change"
        elif code == 2 and len(parts) >= 7:
            thresh_km, dist_km, mag, event_id = parts[3], parts[4], parts[5], parts[6]
            description = f"earthquake {event_id} M{mag} @ {dist_km}km (threshold {thresh_km}km)"
        else:
            continue
        events.append(LoggedEvent(date=date, code=code, description=description))
    return events


def reduce_step_epochs(epoch_decyr: list[float], t_years: np.ndarray) -> tuple[list[float], dict[float, str]]:
    """Drop degenerate epochs (outside the station's observed span, so
    their Heaviside column is all-0 or all-1 -- exactly collinear with
    the intercept) and collapse epochs whose Heaviside column is an
    exact duplicate of one already kept (two steps landing in the same
    observation gap produce identical columns, which would make the
    design matrix rank-deficient). Mirrors offset_fix_stations.py's
    reduce_step_epochs. Returns (kept_epochs, {dropped_epoch: reason})."""
    epochs = sorted(set(epoch_decyr))
    if not epochs:
        return [], {}
    H = np.column_stack([(t_years >= e).astype(np.uint8) for e in epochs])
    keep: list[float] = []
    sig: dict[bytes, float] = {}
    dropped: dict[float, str] = {}
    for e, col in zip(epochs, H.T):
        if col.all() or not col.any():
            dropped[e] = "degenerate (outside station's observed span)"
            continue
        key = col.tobytes()
        if key in sig:
            dropped[e] = f"duplicate of epoch {sig[key]:.4f} (same Heaviside column)"
            continue
        sig[key] = e
        keep.append(e)
    return sorted(keep), dropped


def build_design(t_years: np.ndarray, step_epochs: list[float]) -> np.ndarray:
    """Intercept + one Heaviside column per step epoch -- no trend, no
    seasonal terms, exactly matching offset_fix_stations.py's
    build_design."""
    cols = [np.ones_like(t_years)]
    for e in step_epochs:
        cols.append((t_years >= e).astype(float))
    return np.column_stack(cols)


def iterative_mad_fit(y: np.ndarray, A: np.ndarray, k: float = K_MAD,
                       max_iter: int = MAX_ITER) -> tuple[np.ndarray, np.ndarray]:
    """Iterative MAD-trimmed ordinary least squares: refit, compute a
    robust center/scale (median, 1.4826*MAD) from the currently-masked
    residuals, re-mask to points within k*MAD of center, repeat until
    the mask stops changing or max_iter is reached. Exact mirror of
    offset_fix_stations.py's iterative_mad_fit."""
    mask = np.isfinite(y)
    coef = None
    for _ in range(max_iter):
        coef, *_ = np.linalg.lstsq(A[mask], y[mask], rcond=None)
        r = y - A @ coef
        med = np.median(r[mask])
        mad = max(1.4826 * np.median(np.abs(r[mask] - med)), 1e-12)
        new_mask = np.isfinite(y) & (np.abs(r - med) <= k * mad)
        if np.array_equal(new_mask, mask):
            break
        mask = new_mask
    return coef, mask


def correct_documented_offsets(t_years: np.ndarray, date: np.ndarray, y_mm: np.ndarray, station: str,
                                steps_path: Path | None = None,
                                ) -> tuple[np.ndarray, np.ndarray, list[OffsetDecision]]:
    """Returns (corrected_y_mm, jump_component_mm, decisions).

    jump_component_mm is the FULL fitted model (intercept + every
    applied step), matching offset_fix_stations.py's
    `corrected = x_mm - (A @ coef)` convention -- unlike the previous
    Huber-RLM version of this module, there is no separate
    "confirmed vs. rejected" significance test: every non-degenerate,
    non-duplicate documented step is corrected. If the station has no
    logged events at all, y_mm is returned unchanged and `decisions` is
    empty.
    """
    events = parse_steps_for_station(station, steps_path)
    if not events:
        return y_mm.copy(), np.zeros_like(y_mm), []

    event_by_decyr: dict[float, list[LoggedEvent]] = {}
    for ev in events:
        decyr = float(to_decimal_year(np.array([np.datetime64(ev.date)]))[0])
        event_by_decyr.setdefault(decyr, []).append(ev)

    raw_epochs = list(event_by_decyr.keys())
    kept, dropped = reduce_step_epochs(raw_epochs, t_years)

    decisions: list[OffsetDecision] = []
    for e, reason in dropped.items():
        for ev in event_by_decyr[e]:
            decisions.append(OffsetDecision(event=ev, step_decyr=e, estimated_jump_mm=0.0,
                                             applied=False, reason=reason))

    if not kept:
        decisions.sort(key=lambda d: d.step_decyr)
        return y_mm.copy(), np.zeros_like(y_mm), decisions

    A = build_design(t_years, kept)
    coef, mask = iterative_mad_fit(y_mm, A)
    jump_component_mm = A @ coef
    corrected_y_mm = y_mm - jump_component_mm

    for i, e in enumerate(kept):
        for ev in event_by_decyr[e]:
            decisions.append(OffsetDecision(event=ev, step_decyr=e, estimated_jump_mm=float(coef[i + 1]),
                                             applied=True, reason=""))

    decisions.sort(key=lambda d: d.step_decyr)
    return corrected_y_mm, jump_component_mm, decisions

"""Preprocessing of a real GNSS vertical series before separation (thesis Sect. 1.4.2).

Steps (as applied to the 629 IGS stations of the thesis):
  1. documented discontinuities as fixed-date Heaviside steps (`steps`);
  2. robust least-squares fit of mean + trend + annual + semi-annual + steps, iteratively clipping residuals
     beyond 4 x MAD (at most 8 iterations);
  3. an epoch is an outlier only if BOTH the global 4 x MAD test and the local Hampel filter (half-window 7 days,
     4 sigma) flag it on the residuals of that fit; outliers are removed, nothing is interpolated;
  4. refit on the kept epochs; remove mean, trend and steps; KEEP the seasonal terms (they are signal);
  5. selection: completeness > 90 % between first and last kept epoch and span > 3 years.

Origin: `hampel_flags` and `preprocess` of thesis_reproduction/07_real_gnss_application/igs/run_igs_real_gnss.py.
The numerical steps are unchanged; file reading and the IGS position check were moved out (loadsep.io).
Note: the NGL series of the thesis were preprocessed with a different chain (NOT jump detection; see
thesis_reproduction/07_real_gnss_application/ngl/chain3); that chain is archived, not part of this package.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PreprocessConfig:
    start: str = "2000-01-01"
    end: str = "2022-12-31"
    mad_k: float = 4.0
    max_iter: int = 8
    hampel_half_window: int = 7
    hampel_k: float = 4.0
    min_epochs: int = 365
    min_completeness: float = 0.90
    min_span_years: float = 3.0


def hampel_flags(r: np.ndarray, hw: int = 7, ns: float = 4.0) -> np.ndarray:
    """Local outliers: |r - rolling median| > ns * 1.4826 * rolling MAD (window 2 hw + 1, centred, by epoch)."""
    s = pd.Series(r)
    med = s.rolling(2 * hw + 1, center=True, min_periods=1).median()
    d = (s - med).abs()
    mad = 1.4826 * d.rolling(2 * hw + 1, center=True, min_periods=1).median()
    return (d > (ns * mad).clip(lower=1e-6)).values


def design_matrix(dates: pd.DatetimeIndex, steps) -> tuple[np.ndarray, list]:
    """Columns: 1, t, sin/cos annual, sin/cos semi-annual, one Heaviside column per step inside the record.
    t in years from the first epoch; the seasonal phase uses decimal years (day-of-year - 0.5) / 365.25."""
    dy = np.asarray(dates.year + (dates.dayofyear - 0.5) / 365.25, float)
    t = dy - dy[0]
    cols = [np.ones_like(t), t, np.sin(2 * np.pi * dy), np.cos(2 * np.pi * dy),
            np.sin(4 * np.pi * dy), np.cos(4 * np.pi * dy)]
    stp = [pd.Timestamp(s) for s in steps if dates[0] < pd.Timestamp(s) <= dates[-1]]
    for s in stp:
        cols.append((dates >= s).astype(float))
    return np.column_stack(cols), stp


def robust_trajectory(dates, y_mm, steps=(), cfg: PreprocessConfig = PreprocessConfig()):
    """Clean and reduce one daily vertical series.

    dates : daily epochs (one value per day); y_mm : heights in mm; steps : documented discontinuity dates.
    Returns (series, info):
      series  pd.Series (mm) of the kept epochs with mean, trend and steps removed (seasonal kept), or None if the
              station fails the selection criteria;
      info    dict with first/last epoch, n_obs, span_years, completeness, n_steps, n_outliers, status."""
    d = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    y = np.asarray(y_mm, float)
    order = np.argsort(d.values, kind="stable")
    d, y = d[order], y[order]
    inwin = (d >= pd.Timestamp(cfg.start)) & (d <= pd.Timestamp(cfg.end))
    d, y = d[inwin], y[inwin]
    info = {}
    if len(d) < cfg.min_epochs:
        return None, dict(info, status=f"too few epochs in {cfg.start[:4]}-{cfg.end[:4]}")
    A, stp = design_matrix(d, steps)
    nb = 6
    ok = np.isfinite(y)
    mask = ok.copy()
    for _ in range(cfg.max_iter):
        coef, *_ = np.linalg.lstsq(A[mask], y[mask], rcond=None)
        r = y - A @ coef
        med = np.median(r[mask]); mad = 1.4826 * np.median(np.abs(r[mask] - med))
        new = ok & (np.abs(r - med) <= cfg.mad_k * mad)
        if new.sum() == mask.sum():
            break
        mask = new
    r = y - A @ coef
    med = np.median(r[ok]); mad = 1.4826 * np.median(np.abs(r[ok] - med))
    keep = ok & ~((np.abs(r - med) > cfg.mad_k * mad) & hampel_flags(r, cfg.hampel_half_window, cfg.hampel_k))
    coef, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
    t = A[:, 1]
    det = y - coef[0] - coef[1] * t - (A[:, nb:] @ coef[nb:] if stp else 0.0)
    dk = d[keep]
    span = (dk[-1] - dk[0]).days + 1
    info.update(first=str(dk[0].date()), last=str(dk[-1].date()), n_obs=len(dk), span_years=span / 365.25,
                completeness=len(dk) / span, n_steps=len(stp), n_outliers=int((ok & ~keep).sum()),
                trend_mm_per_yr=float(coef[1]))
    sel = info["completeness"] > cfg.min_completeness and info["span_years"] > cfg.min_span_years
    info["status"] = "ok" if sel else "fails selection criteria"
    return (pd.Series(det[keep], index=dk, name="up_mm") if sel else None), info

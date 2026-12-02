r"""
Per-candidate diagnostics and validation, self-contained (not imported
from Version 2, to avoid depending on that module's private helpers --
the formulas themselves are the same ones documented in Version 2's
README/request, just generalized here to work against a JointFit that
may already contain OTHER confirmed steps).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from experiments.not_jump_detection.not_algorithm import mad_sigma0_scenario1

from .config import V3Config
from .model import JointFit, fit_joint_model, leave_one_out_delta_bic


@dataclass
class CandidateMetrics:
    candidate_epoch: str
    candidate_index: int
    first_detected_iteration: int
    jump_magnitude_mm: float          # local residual median-diff (pre - post), diagnostic
    snr: float
    persistence_ratio: float
    pre_slope_mm_per_yr: float
    post_slope_mm_per_yr: float
    slope_difference_mm_per_yr: float
    delta_BIC: float
    final_jump_mm: float               # joint-model step coefficient (post - pre convention)
    n_before: int
    n_after: int
    min_distance_to_other_jump_days: float
    accepted: bool = False
    rejection_reason: str = ""


def _windowed_median(arr: np.ndarray, idx: int, w: int, side: str) -> tuple[float, int]:
    n = len(arr)
    if side == "pre":
        window = arr[max(0, idx - w):idx]
    else:
        window = arr[idx:min(n, idx + w)]
    if window.size == 0:
        return float("nan"), 0
    return float(np.median(window)), int(window.size)


def local_level_jump(r_mm: np.ndarray, idx: int, w: int) -> float:
    """median(pre) - median(post), same convention as the request/V2."""
    med_pre, n_pre = _windowed_median(r_mm, idx, w, "pre")
    med_post, n_post = _windowed_median(r_mm, idx, w, "post")
    if n_pre == 0 or n_post == 0:
        return float("nan")
    return med_pre - med_post


def local_slope(t_years: np.ndarray, r_mm: np.ndarray, idx: int, w: int, side: str) -> float:
    n = len(r_mm)
    if side == "pre":
        lo = max(0, idx - w)
        tt, yy = t_years[lo:idx], r_mm[lo:idx]
    else:
        hi = min(n, idx + w)
        tt, yy = t_years[idx:hi], r_mm[idx:hi]
    if tt.size < 3 or np.ptp(tt) == 0:
        return float("nan")
    b, _ = np.polyfit(tt, yy, 1)
    return float(b)


def compute_candidate_metrics(
    idx: int, first_iter: int, t_years: np.ndarray, date: np.ndarray, y_mm: np.ndarray,
    joint_fit: JointFit, all_other_tau: list[int], cfg: V3Config,
) -> CandidateMetrics:
    """All local diagnostics (magnitude/SNR/persistence/slope) are
    computed on `joint_fit.residual_mm` -- the residual AFTER removing
    background + every OTHER currently-confirmed step (but not this
    candidate's own step, so its own signature is still visible in the
    residual being tested). `final_jump_mm` and `delta_BIC` come from a
    fresh leave-one-out fit that DOES include this candidate."""
    r_mm = joint_fit.residual_mm
    sigma_robust = mad_sigma0_scenario1(r_mm)
    w1 = cfg.validation_window_obs
    w2 = w1 * cfg.persistence_window_multiplier
    ws = cfg.slope_window_obs
    n = len(y_mm)

    J1 = local_level_jump(r_mm, idx, w1)
    J2 = local_level_jump(r_mm, idx, w2)
    snr = abs(J1) / sigma_robust if np.isfinite(J1) and sigma_robust > 0 else float("nan")
    persistence_ratio = abs(J2 - J1) / abs(J1) if (np.isfinite(J1) and np.isfinite(J2) and abs(J1) > 1e-9) else float("inf")

    pre_slope = local_slope(t_years, r_mm, idx, ws, "pre")
    post_slope = local_slope(t_years, r_mm, idx, ws, "post")
    slope_diff = post_slope - pre_slope if np.isfinite(pre_slope) and np.isfinite(post_slope) else float("nan")

    delta_bic = leave_one_out_delta_bic(t_years, y_mm, all_other_tau, idx)
    fit_with = fit_joint_model(t_years, y_mm, all_other_tau + [idx], robust=False)
    final_jump = fit_with.jumps_mm[idx]

    n_before = min(idx, w1)
    n_after = min(n - idx, w1)

    other_dates = [np.datetime64(date[t]).astype("datetime64[D]") for t in all_other_tau]
    this_date = np.datetime64(date[idx]).astype("datetime64[D]")
    if other_dates:
        min_dist = float(min(abs((this_date - d) / np.timedelta64(1, "D")) for d in other_dates))
    else:
        min_dist = float("inf")

    epoch_str = str(np.asarray(date[idx]).astype("datetime64[D]"))
    return CandidateMetrics(
        candidate_epoch=epoch_str, candidate_index=int(idx), first_detected_iteration=first_iter,
        jump_magnitude_mm=J1, snr=snr, persistence_ratio=persistence_ratio,
        pre_slope_mm_per_yr=pre_slope, post_slope_mm_per_yr=post_slope, slope_difference_mm_per_yr=slope_diff,
        delta_BIC=delta_bic, final_jump_mm=final_jump,
        n_before=n_before, n_after=n_after, min_distance_to_other_jump_days=min_dist,
    )


def decide(m: CandidateMetrics, snr_thr: float, persist_eps: float, bic_thr: float) -> None:
    """Fills in m.accepted / m.rejection_reason IN PLACE."""
    reasons = []
    if not (np.isfinite(m.snr) and m.snr >= snr_thr):
        reasons.append(f"SNR {m.snr:.2f} < {snr_thr:.2f}")
    if not (m.persistence_ratio < persist_eps):
        pr = "inf" if not np.isfinite(m.persistence_ratio) else f"{m.persistence_ratio:.2f}"
        reasons.append(f"persistence {pr} >= {persist_eps:.2f}")
    if not (m.delta_BIC >= bic_thr):
        reasons.append(f"delta_BIC {m.delta_BIC:.2f} < {bic_thr:.2f}")
    m.accepted = len(reasons) == 0
    m.rejection_reason = "; ".join(reasons)


def metrics_to_dataframe(results: list[CandidateMetrics]) -> pd.DataFrame:
    return pd.DataFrame([{
        "candidate_epoch": m.candidate_epoch,
        "candidate_index": m.candidate_index,
        "first_detected_iteration": m.first_detected_iteration,
        "final_jump_magnitude_mm": m.final_jump_mm,
        "snr": m.snr,
        "persistence_ratio": m.persistence_ratio,
        "pre_slope": m.pre_slope_mm_per_yr,
        "post_slope": m.post_slope_mm_per_yr,
        "slope_difference": m.slope_difference_mm_per_yr,
        "delta_BIC": m.delta_BIC,
        "n_before": m.n_before,
        "n_after": m.n_after,
        "minimum_distance_to_other_jump_days": m.min_distance_to_other_jump_days,
        "accepted": m.accepted,
        "rejection_reason": m.rejection_reason,
    } for m in results])

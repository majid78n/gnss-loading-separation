r"""
The Version 3 iterative algorithm (Steps 0-6 of the request).

    iteration n:
      1. joint-fit background + CURRENTLY CONFIRMED steps        (Step 3/4)
      2. run NOT on the resulting residual                        (Step 1, repeated)
      3. merge newly-found candidates into the running pool        ("do not double-count")
      4. validate EVERY candidate in the pool against this          (Step 2/6, loose thresholds
         iteration's model (leave-one-out Delta-BIC + SNR +          while iterating)
         persistence + slope diagnostic)
      5. the accepted subset becomes "confirmed" for iteration n+1
      6. stop if nothing changed, or max_iterations reached          (Step 5)

    FINAL PASS (Step 6): every candidate ever seen is re-validated
    against the converged model using the STRICT (Version-2-equivalent)
    thresholds -- this is the definitive accept/reject classification.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .candidate_ops import CandidateMetrics, compute_candidate_metrics, decide, metrics_to_dataframe
from .config import V3Config
from .merge import merge_new_into_existing
from .model import JointFit, fit_joint_model

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent.parent))
from experiments.not_jump_detection.not_algorithm import detect_jumps_not


@dataclass
class IterationRecord:
    iteration: int
    n_candidates: int
    candidate_epochs: list
    n_confirmed: int
    confirmed_epochs: list
    rmse_mm: float
    mad_mm: float
    bic: float
    new_candidates: list
    removed_candidates: list
    model_improvement_bic: float
    converged: bool


@dataclass
class V3Result:
    iterations: list          # list[IterationRecord]
    residual_history: list    # list[np.ndarray], residual at the START of each iteration
    joint_history: list       # list[JointFit], the fit used to produce that iteration's residual
    final_metrics: list       # list[CandidateMetrics], Step-6 final classification, ALL candidates ever seen
    final_model: JointFit      # background + FINAL CONFIRMED steps only
    n_iterations_used: int
    converged: bool


def run_iterative_pipeline(t_years: np.ndarray, date: np.ndarray, y_mm: np.ndarray, cfg: V3Config) -> V3Result:
    n = len(y_mm)
    confirmed: list[int] = []
    all_candidates: list[int] = []
    first_detected: dict[int, int] = {}

    iterations: list[IterationRecord] = []
    residual_history: list[np.ndarray] = []
    joint_history: list[JointFit] = []
    prev_bic = None
    converged = False
    it = 0

    for it in range(cfg.max_iterations + 1):
        # --- Step 3/4: joint fit with the CURRENTLY confirmed steps ---
        joint = fit_joint_model(t_years, y_mm, confirmed, robust=cfg.background_robust, huber_t=cfg.robust_huber_t)
        residual_history.append(joint.residual_mm)
        joint_history.append(joint)

        # --- Step 1 (repeated): NOT on the updated residual ---
        not_result = detect_jumps_not(joint.residual_mm, M=cfg.M_intervals, alpha=cfg.ssic_alpha,
                                       q_max=cfg.q_max, seed=cfg.seed, standardize=True)
        raw_new = sorted(not_result.change_points)

        # --- merge into the running candidate pool ("do not double-count jumps") ---
        all_candidates, genuinely_new = merge_new_into_existing(all_candidates, raw_new, date, cfg.merge_tolerance_days)
        for idx in genuinely_new:
            first_detected[idx] = it

        # --- Step 2/6 (loose, iteration-level thresholds): validate EVERY candidate
        #     currently in the pool against THIS iteration's confirmed baseline ---
        # Speed note: for any idx NOT currently confirmed, `baseline = [c
        # for c in confirmed if c != idx]` is just `confirmed` itself
        # unchanged -- refitting the (expensive, RLM) joint model for
        # every such candidate separately was pure redundant work (the
        # dominant remaining per-station cost after the NOT-search
        # vectorization). Compute that one shared fit once and reuse it;
        # only candidates that ARE in `confirmed` need their own
        # genuine leave-one-out refit. Produces IDENTICAL metrics to the
        # original per-candidate loop -- same fit, just computed once.
        confirmed_set = set(confirmed)
        unconfirmed_baseline_joint = fit_joint_model(t_years, y_mm, confirmed, robust=cfg.background_robust,
                                                      huber_t=cfg.robust_huber_t)
        metrics: list[CandidateMetrics] = []
        for idx in all_candidates:
            if idx in confirmed_set:
                baseline = [c for c in confirmed if c != idx]
                baseline_joint = fit_joint_model(t_years, y_mm, baseline, robust=cfg.background_robust,
                                                  huber_t=cfg.robust_huber_t)
            else:
                baseline = confirmed
                baseline_joint = unconfirmed_baseline_joint
            m = compute_candidate_metrics(idx, first_detected[idx], t_years, date, y_mm,
                                           baseline_joint, baseline, cfg)
            decide(m, cfg.snr_threshold_iteration, cfg.persistence_eps_iteration, cfg.delta_bic_threshold_iteration)
            metrics.append(m)

        confirmed_next = sorted(m.candidate_index for m in metrics if m.accepted)
        removed = sorted(set(confirmed) - set(confirmed_next))
        newly_confirmed = sorted(set(confirmed_next) - set(confirmed))

        model_improvement = (prev_bic - joint.bic) if prev_bic is not None else float("nan")

        is_converged = (set(confirmed_next) == set(confirmed)) and (len(genuinely_new) == 0)

        iterations.append(IterationRecord(
            iteration=it,
            n_candidates=len(all_candidates),
            candidate_epochs=[str(np.asarray(date[i]).astype("datetime64[D]")) for i in all_candidates],
            n_confirmed=len(confirmed_next),
            confirmed_epochs=[str(np.asarray(date[i]).astype("datetime64[D]")) for i in confirmed_next],
            rmse_mm=joint.rmse_mm, mad_mm=joint.mad_mm, bic=joint.bic,
            new_candidates=[str(np.asarray(date[i]).astype("datetime64[D]")) for i in genuinely_new],
            removed_candidates=[str(np.asarray(date[i]).astype("datetime64[D]")) for i in removed],
            model_improvement_bic=model_improvement,
            converged=is_converged,
        ))

        prev_bic = joint.bic
        confirmed = confirmed_next

        if is_converged:
            converged = True
            break

    # --- Step 6: FINAL pass, strict thresholds, every candidate ever seen,
    #     scored against the converged confirmed set ---
    confirmed_set = set(confirmed)
    unconfirmed_baseline_joint = fit_joint_model(t_years, y_mm, confirmed, robust=cfg.background_robust,
                                                  huber_t=cfg.robust_huber_t)
    final_metrics: list[CandidateMetrics] = []
    for idx in all_candidates:
        if idx in confirmed_set:
            baseline = [c for c in confirmed if c != idx]
            baseline_joint = fit_joint_model(t_years, y_mm, baseline, robust=cfg.background_robust,
                                              huber_t=cfg.robust_huber_t)
        else:
            baseline = confirmed
            baseline_joint = unconfirmed_baseline_joint
        m = compute_candidate_metrics(idx, first_detected[idx], t_years, date, y_mm,
                                       baseline_joint, baseline, cfg)
        decide(m, cfg.snr_threshold_final, cfg.persistence_eps_final, cfg.delta_bic_threshold_final)
        final_metrics.append(m)

    final_confirmed_idx = sorted(m.candidate_index for m in final_metrics if m.accepted)
    final_model = fit_joint_model(t_years, y_mm, final_confirmed_idx, robust=cfg.background_robust,
                                   huber_t=cfg.robust_huber_t)

    return V3Result(
        iterations=iterations, residual_history=residual_history, joint_history=joint_history,
        final_metrics=final_metrics, final_model=final_model,
        n_iterations_used=it + 1, converged=converged,
    )


def iterations_to_dataframe(iterations: list[IterationRecord]) -> pd.DataFrame:
    return pd.DataFrame([{
        "iteration": r.iteration,
        "number_of_candidates": r.n_candidates,
        "candidate_epochs": "; ".join(r.candidate_epochs),
        "number_confirmed": r.n_confirmed,
        "RMSE_mm": r.rmse_mm,
        "MAD_mm": r.mad_mm,
        "BIC": r.bic,
        "new_candidates": "; ".join(r.new_candidates) or "(none)",
        "removed_candidates": "; ".join(r.removed_candidates) or "(none)",
        "model_improvement_BIC": r.model_improvement_bic,
        "converged": r.converged,
    } for r in iterations])

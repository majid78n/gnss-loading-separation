r"""
Version 3 configuration. Every tunable parameter, documented.

Version 3 differs from Version 2 in one specific, isolated way: the
background (trend + annual + semiannual) and every confirmed step are
estimated JOINTLY in one regression, and this joint model is refined
iteratively as new candidate jumps are found and validated. Nothing
about the NOT engine itself, or the philosophy of the validation tests
(SNR / persistence / slope / Delta-BIC), changes from Version 2 -- see
README.md for the exact list of what changed and what didn't.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class V3Config:
    # ------------------------------------------------------------------
    # NOT algorithm -- identical defaults to Version 1/2, run fresh on
    # each iteration's updated residual.
    # ------------------------------------------------------------------
    M_intervals: int = 2000
    seed: int = 42
    ssic_alpha: float = 1.0
    q_max: int = 25

    # ------------------------------------------------------------------
    # Joint regression (background + all currently-confirmed steps)
    # ------------------------------------------------------------------
    background_robust: bool = True
    """Use Huber-norm robust regression (statsmodels RLM) for the joint
    fit used to PRODUCE the residual that NOT searches on each
    iteration. Rationale, extended from Version 2: even with confirmed
    steps now included as explicit regressors, isolated noise spikes or
    a not-yet-confirmed jump can still pull an OLS fit; Huber
    down-weighting protects the background/step estimates used to build
    the search residual. The FINAL Delta-BIC / significance tests
    (Step 6) always use plain OLS regardless of this setting, because
    BIC needs a proper Gaussian log-likelihood, which a robust
    M-estimate does not cleanly provide (documented again at the point
    of use in model.py)."""

    robust_huber_t: float = 1.345
    """Huber tuning constant (statsmodels default, ~95% Gaussian
    efficiency)."""

    max_iterations: int = 8
    """Hard cap on refinement iterations (request's suggested range is
    5-10; 8 chosen as a reasonable middle value -- convergence is
    expected well before this on a single-station run, and the printed
    iteration table shows exactly how many were actually used)."""

    # ------------------------------------------------------------------
    # Candidate validation -- TWO threshold sets, exactly as the request
    # asks for: permissive while iterating (Step 2 says "do not make the
    # thresholds excessively strict at this stage"), strict for the
    # final Step 6 classification (identical to Version 2's own
    # thresholds, so Version 2 vs Version 3's FINAL decisions are
    # directly comparable on equal footing).
    # ------------------------------------------------------------------
    validation_window_obs: int = 30
    persistence_window_multiplier: int = 2
    slope_window_obs: int = 60

    snr_threshold_iteration: float = 2.0
    """SNR floor used ONLY to decide whether a candidate stays in the
    step design matrix going into the NEXT iteration. Deliberately
    looser than the final threshold (3.0): the purpose at this stage is
    only to keep the joint model from being needlessly re-biased by
    obviously spurious candidates, not to make the final call -- that
    happens once, at the end, in Step 6."""
    persistence_eps_iteration: float = 0.7
    delta_bic_threshold_iteration: float = 10.0

    snr_threshold_final: float = 3.0
    """Same value and same justification as Version 2's snr_threshold
    (~3-sigma rule of thumb) -- used only for the Step 6 final
    classification, so Version 2 and Version 3's confirmed-jump lists
    are comparable under identical final criteria."""
    persistence_eps_final: float = 0.5
    delta_bic_threshold_final: float = 10.0
    """Kass & Raftery (1995) "very strong evidence" cutoff, same as
    Version 2. See the Version 2 README for the caveat about this
    threshold's limited discriminating power at large n -- SNR remains
    the primary filter here too, for the same reason."""

    # ------------------------------------------------------------------
    # Merge / de-duplication of candidates across iterations
    # ------------------------------------------------------------------
    merge_tolerance_days: int = 45
    """Two candidate epochs (from different iterations, or a repeat
    detection in the same iteration) within this many calendar days of
    each other are treated as the SAME physical event and merged to one
    entry, keeping the earliest-detected index as canonical (its
    magnitude is re-estimated fresh at every iteration's joint fit
    regardless, so nothing about the merge freezes the estimate -- only
    the epoch label is kept stable for interpretability). Chosen shorter
    than Version 2's min_separation_days (60d, a safeguard against
    reporting two DISTINCT nearby real events as one) because this
    tolerance's job is different: it prevents the SAME NOT search
    result from re-appearing as a "new" candidate purely because the
    residual shifted slightly between iterations."""

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------
    convergence_bic_tol: float = 1e-6
    """Iteration stops early if BOTH the confirmed-candidate set is
    unchanged from the previous iteration AND no new raw NOT detections
    appeared (see iterate.py) -- this tolerance is a numerical safety
    margin only, not the primary convergence test."""

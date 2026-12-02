r"""
Joint background + step regression -- the core methodological change in
Version 3.

    x(t) = beta0 + beta1*t
           + A1*sin(2*pi*t) + B1*cos(2*pi*t)
           + A2*sin(4*pi*t) + B2*cos(4*pi*t)
           + sum_k J_k * H(t - tau_k)
           + eps(t)

ALL of beta0, beta1, A1, B1, A2, B2, J_1...J_K are estimated in ONE
regression, together -- never trend/seasonal first and steps second (or
vice versa). This is the direct fix for Version 2's problem: fitting the
background before the steps existed as regressors let real steps leak
into (and bias) the fitted trend, producing the "ramps between jumps"
seen in Version 2's residual for EDE_.

`tau_k` are given as OBSERVATION INDICES (into the actual, non-gap-
filled observation sequence -- consistent with V1/V2), so H(t-tau_k) is
implemented as an exact 0/1 indicator on the observation index, robust
to gaps by construction (no calendar-time interpolation involved).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import statsmodels.api as sm


def background_design(t_years: np.ndarray) -> np.ndarray:
    """[1, t, sin(2*pi*t), cos(2*pi*t), sin(4*pi*t), cos(4*pi*t)]."""
    t_years = np.asarray(t_years, dtype=float)
    return np.column_stack([
        np.ones_like(t_years), t_years,
        np.sin(2 * np.pi * t_years), np.cos(2 * np.pi * t_years),
        np.sin(4 * np.pi * t_years), np.cos(4 * np.pi * t_years),
    ])


def step_design(n: int, tau_indices: list[int]) -> np.ndarray:
    """One column per tau: H_i = 1 if observation i >= tau, else 0.
    Shape (n, len(tau_indices)); empty (n, 0) if no steps."""
    if not tau_indices:
        return np.zeros((n, 0))
    idx = np.arange(n)
    return np.column_stack([(idx >= tau).astype(float) for tau in sorted(tau_indices)])


def full_design(t_years: np.ndarray, tau_indices: list[int]) -> tuple[np.ndarray, list[int]]:
    """Background columns + one step column per (sorted) tau. Returns
    (X, sorted_tau_indices) -- the sorted order is what coefficient
    order in the fit corresponds to."""
    n = len(t_years)
    Xb = background_design(t_years)
    taus_sorted = sorted(tau_indices)
    Xs = step_design(n, taus_sorted)
    return np.column_stack([Xb, Xs]) if Xs.shape[1] else Xb, taus_sorted


@dataclass(frozen=True)
class JointFit:
    t_years: np.ndarray
    y_mm: np.ndarray
    tau_indices: list[int]                 # sorted, same convention as full_design
    beta0: float
    beta1: float
    A1: float
    B1: float
    A2: float
    B2: float
    jumps_mm: dict                          # {tau_index: J_k mm}, post-minus-pre convention
    background_mm: np.ndarray                # beta+harmonics only, evaluated at every t
    jump_component_mm: np.ndarray             # sum_k J_k * H(t-tau_k), evaluated at every t
    fitted_mm: np.ndarray                      # background + jump_component
    residual_mm: np.ndarray                     # y - fitted
    robust: bool
    n_params: int
    rss: float
    bic: float

    @property
    def rmse_mm(self) -> float:
        return float(np.sqrt(np.mean(self.residual_mm ** 2)))

    @property
    def mad_mm(self) -> float:
        return float(1.4826 * np.median(np.abs(self.residual_mm - np.median(self.residual_mm))))


def bic_from_rss(n: int, rss: float, k: int) -> float:
    eps = 1e-12
    return n * np.log(max(rss, eps) / n) + k * np.log(n)


def fit_joint_model(t_years: np.ndarray, y_mm: np.ndarray, tau_indices: list[int],
                     robust: bool = True, huber_t: float = 1.345) -> JointFit:
    """Fit background + all given steps in ONE regression (Step 3/4 of
    the request). robust=True uses Huber RLM (statsmodels); robust=False
    uses plain OLS via lstsq -- see config.py's background_robust for
    the justification of the default, and note this is independent of
    the OLS-only convention used specifically for Delta-BIC comparisons
    in candidate_ops.py.
    """
    t_years = np.asarray(t_years, dtype=float)
    y_mm = np.asarray(y_mm, dtype=float)
    n = len(y_mm)
    X, taus_sorted = full_design(t_years, tau_indices)
    k = X.shape[1]

    if robust:
        res = sm.RLM(y_mm, X, M=sm.robust.norms.HuberT(t=huber_t)).fit()
        coeffs = np.asarray(res.params, dtype=float)
    else:
        coeffs, *_ = np.linalg.lstsq(X, y_mm, rcond=None)

    n_bg = 6
    bg_coeffs = coeffs[:n_bg]
    step_coeffs = coeffs[n_bg:]

    Xb = background_design(t_years)
    background_mm = Xb @ bg_coeffs
    if taus_sorted:
        Xs = step_design(n, taus_sorted)
        jump_component_mm = Xs @ step_coeffs
        jumps_mm = {tau: float(j) for tau, j in zip(taus_sorted, step_coeffs)}
    else:
        jump_component_mm = np.zeros(n)
        jumps_mm = {}

    fitted_mm = background_mm + jump_component_mm
    residual_mm = y_mm - fitted_mm
    rss = float(np.sum(residual_mm ** 2))
    bic = bic_from_rss(n, rss, k)

    return JointFit(
        t_years=t_years, y_mm=y_mm, tau_indices=taus_sorted,
        beta0=float(bg_coeffs[0]), beta1=float(bg_coeffs[1]),
        A1=float(bg_coeffs[2]), B1=float(bg_coeffs[3]),
        A2=float(bg_coeffs[4]), B2=float(bg_coeffs[5]),
        jumps_mm=jumps_mm, background_mm=background_mm, jump_component_mm=jump_component_mm,
        fitted_mm=fitted_mm, residual_mm=residual_mm,
        robust=robust, n_params=k, rss=rss, bic=bic,
    )


def leave_one_out_delta_bic(t_years: np.ndarray, y_mm: np.ndarray,
                             other_tau_indices: list[int], candidate_idx: int) -> float:
    """Delta-BIC = BIC(background + other_taus) - BIC(background +
    other_taus + candidate_idx), i.e. the evidence contributed by THIS
    ONE candidate specifically, in the presence of every OTHER currently
    confirmed step (a proper leave-one-out test -- Version 2, which
    never had more than one step at a time, could only ever compare
    against a step-free background). Always plain OLS (see model
    docstring): BIC requires a genuine Gaussian log-likelihood.
    """
    fit_without = fit_joint_model(t_years, y_mm, other_tau_indices, robust=False)
    fit_with = fit_joint_model(t_years, y_mm, other_tau_indices + [candidate_idx], robust=False)
    return fit_without.bic - fit_with.bic

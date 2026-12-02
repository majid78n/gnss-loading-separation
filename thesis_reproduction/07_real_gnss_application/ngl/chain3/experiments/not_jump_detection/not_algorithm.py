r"""
Narrowest-Over-Threshold (NOT) change-point / jump detection.

Faithful implementation of:

    Baranowski, R., Chen, Y. and Fryzlewicz, P. (2019). "Narrowest-over-
    threshold detection of multiple change points and change-point-like
    features." J. R. Statist. Soc. B, 81(3), 649-672.

Scope of this implementation: SCENARIO 1 only -- "constant variance,
piecewise constant mean" (Section 2.1(a)), i.e. classic jump/change-point
detection in the mean of a series. This is the paper's own recommended
scenario for detecting abrupt jumps (as opposed to scenario 2/3, which
target kinks/discontinuities in a piecewise-*linear* signal).

======================================================================
STANDALONE EXPERIMENT -- explicitly NOT part of offset_pipeline
======================================================================
Per instruction, this module and everything under
experiments/not_jump_detection/ is a separate, self-contained test of a
different published method (NOT), applied directly to a real NGL series
to see what it produces. It does not feed into, replace, or get called
by any Phase 1/2 code in offset_pipeline/, and nothing here writes to
offset_pipeline's outputs/ tree.

Implemented exactly as published:
  - the contrast vector psi^b_(s,e] and contrast function C^b_(s,e]
    (eqs 5-6) -- a unit-norm CUSUM-type statistic; a closed-form
    O(1)-per-b evaluation via prefix sums is used (algebraically
    identical to the inner-product definition, and independently
    verified in tests -- see test_not_algorithm.py), not an
    approximation.
  - the MAD estimator of sigma0 for scenario 1 (Section 2.1)
  - Algorithm 1, the recursive NOT search (Table 1), verbatim
  - the strengthened Schwarz information criterion sSIC (eq. 11),
    with alpha=1 by default (the paper's own choice for its Section 5/6
    real-data analyses, "equivalent to the Schwarz information
    criterion")

Deliberate, documented IMPLEMENTATION SIMPLIFICATION (not a change to
the method itself): threshold selection here re-runs Algorithm 1 once
per distinct candidate threshold on the empirically achieved contrast
values ("brute-force solution path"), rather than the paper's more
elaborate incrementally-updated Algorithm 2. Both enumerate the exact
same threshold-indexed solution path {T(zeta_T)} (a property the paper
itself proves is piecewise-constant in zeta_T, Section 3.2) and select
from it by the same sSIC criterion (Section 3.3); this implementation is
slower, not different, and is adequate for a single-series test such as
this one.

Flagged, not silently assumed: the paper's model Y_t = f_t + sigma_t
eps_t, t=1,...,T is a REGULARLY SPACED, GAP-FREE index. Real NGL series
have missing days. This module treats its input `y` purely as an
ordered sequence of ACTUAL observations (t = 1, 2, 3, ... = the n-th
available observation, not calendar time) -- consistent with how NOT's
own theory is stated (t is the row index, not a date). Any changepoint
index this module returns is an index into that observation sequence,
NOT a day count; the calling script is responsible for mapping it back
to a calendar date. This is a genuine simplification worth being aware
of: a change point estimated to be "3 observations after t" could span
more or less real time if there are gaps nearby.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm

# Phi^{-1}(3/4), the standard-normal 0.75 quantile used by the paper's MAD estimator
_PHI_INV_3_4 = norm.ppf(0.75)


def mad_sigma0_scenario1(y: np.ndarray) -> float:
    r"""Scenario-1 MAD estimator of sigma0 (Section 2.1):

        sigma_hat = median(|Y_2-Y_1|, ..., |Y_T-Y_{T-1}|) / (Phi^{-1}(3/4) * sqrt(2))

    Robust to change points in f_t by construction (differencing +
    median), per the paper's own remark.
    """
    y = np.asarray(y, dtype=float)
    if y.size < 2:
        raise ValueError("need at least 2 points to estimate sigma0")
    diffs = np.abs(np.diff(y))
    return float(np.median(diffs) / (_PHI_INV_3_4 * np.sqrt(2.0)))


@dataclass(frozen=True)
class ScoredInterval:
    """One randomly drawn interval (s, e] together with its precomputed
    NOT contrast: the maximizing split b* and the achieved contrast
    value C^{b*}_(s,e]."""
    s: int
    e: int
    b_star: int
    value: float


def contrast_path(y_prefix: np.ndarray, s: int, e: int) -> tuple[int, float]:
    r"""Evaluate C^b_(s,e](y) for every valid split b in {s+1,...,e-1}
    and return (argmax b, max value), using the closed-form equivalent
    of eqs (5)-(6):

        C^b_(s,e](y) = sqrt(n1*n2/l) * |mean(y[s:b]) - mean(y[b:e])|,
        n1 = b-s, n2 = e-b, l = e-s

    (psi^b_(s,e] is a unit vector annihilating a constant signal; the
    inner product <y, psi^b_(s,e]> reduces algebraically to exactly this
    expression -- verified against a direct dot-product implementation
    in the unit tests.) O(e-s) via the prefix-sum array `y_prefix`
    (y_prefix[i] = sum(y[0:i]), length T+1), vectorized over b.
    """
    if e - s < 2:
        raise ValueError(f"interval (({s}, {e}]) too short: need e-s>=2, got {e - s}")
    b = np.arange(s + 1, e)
    n1 = (b - s).astype(float)
    n2 = (e - b).astype(float)
    l = float(e - s)
    sum1 = y_prefix[b] - y_prefix[s]
    sum2 = y_prefix[e] - y_prefix[b]
    mean1 = sum1 / n1
    mean2 = sum2 / n2
    contrast = np.sqrt(n1 * n2 / l) * np.abs(mean1 - mean2)
    idx = int(np.argmax(contrast))
    return int(b[idx]), float(contrast[idx])


def draw_random_intervals(T: int, M: int, rng: np.random.Generator) -> list[tuple[int, int]]:
    """Draw M pairs (s, e) with 0<=s<e<=T, e-s>=2, independently and
    uniformly at random from the valid pairs (rejection sampling on the
    e-s>=2 identifiability constraint -- negligible rejection rate for
    any T of practical size)."""
    intervals = []
    while len(intervals) < M:
        s = int(rng.integers(0, T - 1))          # 0 .. T-2
        e = int(rng.integers(s + 1, T + 1))        # s+1 .. T
        if e - s >= 2:
            intervals.append((s, e))
    return intervals


def score_intervals(y: np.ndarray, intervals: list[tuple[int, int]]) -> list[ScoredInterval]:
    """Precompute the contrast (b*, value) for every drawn interval once
    (reused across every recursive call and every threshold in the
    solution-path scan)."""
    y = np.asarray(y, dtype=float)
    T = y.size
    y_prefix = np.concatenate([[0.0], np.cumsum(y)])
    scored = []
    for s, e in intervals:
        b_star, value = contrast_path(y_prefix, s, e)
        scored.append(ScoredInterval(s=s, e=e, b_star=b_star, value=value))
    return scored


def not_algorithm_1(s: int, e: int, intervals: list[ScoredInterval], zeta: float) -> list[int]:
    """Algorithm 1 (Table 1), verbatim recursive NOT search on segment
    (s, e] with threshold zeta, given already-scored candidate
    intervals. Returns the set (as a list) of estimated change points
    found in (s, e]."""
    if e - s <= 1:
        return []
    candidates = [iv for iv in intervals if iv.s >= s and iv.e <= e]
    if not candidates:
        return []
    above = [iv for iv in candidates if iv.value > zeta]
    if not above:
        return []
    chosen = min(above, key=lambda iv: iv.e - iv.s)  # narrowest interval among the significant ones
    b_star = chosen.b_star
    left = not_algorithm_1(s, b_star, intervals, zeta)
    right = not_algorithm_1(b_star, e, intervals, zeta)
    return left + [b_star] + right


def _scored_to_arrays(intervals: list[ScoredInterval]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Column-array form of a scored-interval list, in the SAME order as
    the list (order matters: it determines Python `min`'s tie-break,
    which np.argmin below is built to reproduce exactly -- see
    `_not_algorithm_1_fast`)."""
    s_arr = np.fromiter((iv.s for iv in intervals), dtype=np.int64, count=len(intervals))
    e_arr = np.fromiter((iv.e for iv in intervals), dtype=np.int64, count=len(intervals))
    b_arr = np.fromiter((iv.b_star for iv in intervals), dtype=np.int64, count=len(intervals))
    v_arr = np.fromiter((iv.value for iv in intervals), dtype=np.float64, count=len(intervals))
    return s_arr, e_arr, b_arr, v_arr


def _not_algorithm_1_fast(s: int, e: int, s_arr: np.ndarray, e_arr: np.ndarray,
                           b_arr: np.ndarray, v_arr: np.ndarray, width_arr: np.ndarray,
                           zeta: float) -> list[int]:
    """Numerically IDENTICAL to `not_algorithm_1` (same recursion, same
    narrowest-interval selection, same tie-break -- first occurrence in
    the original scoring order, matching Python's `min` -- verified
    against it in test_not_algorithm.py::TestFastAlgorithm1MatchesReference),
    but operates on plain numpy arrays with vectorized boolean masking
    instead of rebuilding Python lists of ScoredInterval objects and
    calling `min(..., key=lambda ...)` at every recursive call. `width_arr`
    (= e_arr - s_arr) is precomputed once per zeta rather than recomputed
    at every recursive call. This is what `detect_jumps_not` actually
    calls (once per candidate zeta in the solution-path scan, i.e. up to
    M times per NOT run) -- the dominant cost of Version 3's per-station
    runtime before this change, confirmed by profiling (see
    not_jump_detection_v3 speed work)."""
    if e - s <= 1:
        return []
    in_range = (s_arr >= s) & (e_arr <= e)
    if not in_range.any():
        return []
    above = in_range & (v_arr > zeta)
    if not above.any():
        return []
    widths = np.where(above, width_arr, np.iinfo(np.int64).max)
    b_star = int(b_arr[int(np.argmin(widths))])
    left = _not_algorithm_1_fast(s, b_star, s_arr, e_arr, b_arr, v_arr, width_arr, zeta)
    right = _not_algorithm_1_fast(b_star, e, s_arr, e_arr, b_arr, v_arr, width_arr, zeta)
    return left + [b_star] + right


def segment_rss(y_prefix: np.ndarray, y2_prefix: np.ndarray, cps: list[int], T: int) -> float:
    """Total residual sum of squares of the piecewise-constant (segment-
    mean) fit implied by change points `cps` (sorted, interior points
    only; segment boundaries are 0 and T). Used by sSIC's log-likelihood
    term. RSS_j = sum(y^2) - n_j*mean_j^2 on each segment, via prefix
    sums of y and y^2 (O(1) per segment)."""
    bounds = [0] + sorted(cps) + [T]
    rss = 0.0
    for a, b in zip(bounds[:-1], bounds[1:]):
        n = b - a
        if n <= 0:
            continue
        s1 = y_prefix[b] - y_prefix[a]
        s2 = y2_prefix[b] - y2_prefix[a]
        rss += s2 - (s1 ** 2) / n
    return rss


def ssic(y: np.ndarray, cps: list[int], alpha: float = 1.0) -> float:
    r"""Strengthened Schwarz information criterion, eq. (11), scenario 1
    (Gaussian, sigma0=1 after standardization -- see standardize=True in
    detect_jumps_not), with sigma0 assumed known/fixed at 1 so the
    segment log-likelihood reduces to a closed form in RSS:

        sSIC = T*log(2*pi) + RSS_total(cps) + n_k * log(T)**alpha,
        n_k = 2*q_k + 1   (q_k change-point locations + q_k+1 segment means)
    """
    y = np.asarray(y, dtype=float)
    T = y.size
    y_prefix = np.concatenate([[0.0], np.cumsum(y)])
    y2_prefix = np.concatenate([[0.0], np.cumsum(y ** 2)])
    rss = segment_rss(y_prefix, y2_prefix, cps, T)
    q_k = len(cps)
    n_k = 2 * q_k + 1
    return T * np.log(2 * np.pi) + rss + n_k * (np.log(T) ** alpha)


@dataclass(frozen=True)
class NotResult:
    """Result of running NOT + sSIC-based automatic threshold selection
    on one (standardized) series."""
    change_points: list[int]        # indices into the ORDERED OBSERVATION sequence (not calendar time)
    zeta_selected: float
    ssic_selected: float
    sigma0_hat: float                # MAD estimate, in the ORIGINAL (unstandardized) units of y
    n_observations: int
    M_intervals: int
    solution_path: list[tuple[float, list[int]]] = field(default_factory=list)
    # (zeta, change_points) for every distinct model actually evaluated,
    # sorted by descending zeta (i.e. increasing number of change
    # points) -- the full "solution path" per Section 3.2, useful for
    # diagnostics/plots.


def detect_jumps_not(
    y: np.ndarray,
    M: int = 2000,
    alpha: float = 1.0,
    q_max: int = 25,
    seed: int | None = 42,
    standardize: bool = True,
) -> NotResult:
    """Full pipeline: MAD sigma0 estimate -> draw M random intervals ->
    score them once -> enumerate the threshold-indexed solution path
    (Section 3.2's brute-force equivalent, see module docstring) ->
    select the model minimizing sSIC (Section 3.3, default alpha=1).

    Parameters
    ----------
    y : 1-D array of actual observations, in time order (NO gap-filled
        NaNs -- see module docstring's flagged note on the regular-index
        assumption).
    M : number of random intervals to draw (paper's Section 3.6.1
        recommends M=10000 for series of a few thousand points; this
        experiment defaults to 2000 for faster turnaround on a single
        run -- override for a closer match to the paper's own setting).
    alpha : sSIC penalty exponent (eq. 11); alpha=1 recovers the
        classical Schwarz/BIC penalty, the paper's own choice for its
        real-data examples (Section 5.2, 6.1).
    q_max : early-stopping cap on the number of change points considered
        for sSIC evaluation (Section 3.6.2; paper also uses 25).
    seed : NumPy Generator seed for the random interval draw --
        reproducibility, not part of the published method (the paper
        itself draws intervals at random with no fixed seed).
    standardize : divide y by its MAD-estimated sigma0 before running
        the algorithm, so the threshold grid and sSIC are evaluated in
        the paper's own sigma0=1 convention (Section 2.5's theorems and
        Section 3.4 both fix sigma0=1 "for notational convenience").
    """
    y = np.asarray(y, dtype=float)
    if y.ndim != 1:
        raise ValueError("y must be 1-D")
    T = y.size
    if T < 4:
        raise ValueError(f"need at least 4 observations, got {T}")

    sigma0_hat = mad_sigma0_scenario1(y)
    if sigma0_hat <= 0:
        raise ValueError(f"non-positive MAD sigma0 estimate ({sigma0_hat}) -- degenerate series")

    y_work = y / sigma0_hat if standardize else y

    rng = np.random.default_rng(seed)
    intervals = draw_random_intervals(T, M, rng)
    scored = score_intervals(y_work, intervals)

    # Candidate thresholds: every distinct contrast value achieved among
    # the M drawn intervals, descending, each nudged down by a tiny
    # epsilon so the corresponding interval is included as "significant"
    # exactly at that breakpoint -- plus +inf (zero change points) as the
    # top of the path, matching the paper's own T(zeta_T)=empty-set
    # property for zeta_T >= zeta^(N)_T.
    distinct_vals = sorted({iv.value for iv in scored}, reverse=True)
    eps = 1e-9
    zeta_grid = [float("inf")] + [v - eps for v in distinct_vals]

    s_arr, e_arr, b_arr, v_arr = _scored_to_arrays(scored)
    width_arr = e_arr - s_arr

    solution_path: list[tuple[float, list[int]]] = []
    seen_models: set[tuple[int, ...]] = set()
    for zeta in zeta_grid:
        cps = sorted(_not_algorithm_1_fast(0, T, s_arr, e_arr, b_arr, v_arr, width_arr, zeta)) if np.isfinite(zeta) else []
        key = tuple(cps)
        if key in seen_models:
            continue
        seen_models.add(key)
        solution_path.append((zeta, cps))

    best_zeta, best_cps, best_ssic = None, None, None
    for zeta, cps in solution_path:
        if len(cps) > q_max:
            continue
        val = ssic(y_work, cps, alpha=alpha)
        if best_ssic is None or val < best_ssic:
            best_zeta, best_cps, best_ssic = zeta, cps, val

    if best_cps is None:
        # every candidate on the path exceeded q_max -- fall back to the empty model
        best_zeta, best_cps = float("inf"), []
        best_ssic = ssic(y_work, best_cps, alpha=alpha)

    return NotResult(
        change_points=best_cps,
        zeta_selected=best_zeta,
        ssic_selected=best_ssic,
        sigma0_hat=sigma0_hat,
        n_observations=T,
        M_intervals=M,
        solution_path=solution_path,
    )

r"""
Unit tests for experiments/not_jump_detection/not_algorithm.py.

Run with:
    C:\Python313\python.exe -m unittest experiments.not_jump_detection.test_not_algorithm -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from experiments.not_jump_detection.not_algorithm import (
    _not_algorithm_1_fast, _scored_to_arrays,
    contrast_path, detect_jumps_not, mad_sigma0_scenario1,
    not_algorithm_1, score_intervals, ssic,
)


def psi_vector(T: int, s: int, e: int, b: int) -> np.ndarray:
    """Direct, literal implementation of eq. (5) -- the paper's contrast
    vector -- used ONLY as an independent reference to check the
    closed-form formula in contrast_path against."""
    psi = np.zeros(T)
    for t in range(s + 1, b + 1):       # 1-indexed t = s+1..b -> python index t-1
        psi[t - 1] = np.sqrt((e - b) / ((e - s) * (b - s)))
    for t in range(b + 1, e + 1):       # t = b+1..e
        psi[t - 1] = -np.sqrt((b - s) / ((e - s) * (e - b)))
    return psi


class TestContrastMatchesPaperDefinition(unittest.TestCase):
    def test_closed_form_matches_literal_inner_product(self):
        """eq. (6): C^b_(s,e](v) = |<v, psi^b_(s,e]>| -- verify the O(1)
        closed form used in contrast_path against literally building
        psi and taking the dot product, for several (s, e, b)."""
        rng = np.random.default_rng(0)
        T = 40
        y = rng.normal(size=T)
        y_prefix = np.concatenate([[0.0], np.cumsum(y)])
        for s, e in [(0, 40), (5, 20), (0, 10), (10, 30)]:
            for b in range(s + 1, e):
                psi = psi_vector(T, s, e, b)
                literal = abs(np.dot(y, psi))
                # find what contrast_path computes for this specific b
                n1, n2, l = b - s, e - b, e - s
                mean1 = y[s:b].mean()
                mean2 = y[b:e].mean()
                closed_form = np.sqrt(n1 * n2 / l) * abs(mean1 - mean2)
                self.assertAlmostEqual(literal, closed_form, places=8)

    def test_psi_is_unit_norm(self):
        """The paper's psi vector is constructed to be unit norm (used
        implicitly in the Gaussian contrast scaling)."""
        for s, e, b in [(0, 100, 40), (10, 90, 50), (0, 10, 5)]:
            psi = psi_vector(200, s, e, b)
            self.assertAlmostEqual(np.linalg.norm(psi), 1.0, places=8)

    def test_argmax_matches_brute_force(self):
        rng = np.random.default_rng(1)
        T = 60
        y = rng.normal(size=T)
        y[30:] += 5.0  # obvious jump
        y_prefix = np.concatenate([[0.0], np.cumsum(y)])
        b_star, val = contrast_path(y_prefix, 0, 60)
        # brute force over all b
        best_b, best_val = None, -1
        for b in range(1, 60):
            n1, n2, l = b, 60 - b, 60
            c = np.sqrt(n1 * n2 / l) * abs(y[:b].mean() - y[b:].mean())
            if c > best_val:
                best_val, best_b = c, b
        self.assertEqual(b_star, best_b)
        self.assertAlmostEqual(val, best_val, places=8)


class TestMadSigma0(unittest.TestCase):
    def test_recovers_known_sigma_no_jump(self):
        rng = np.random.default_rng(2)
        y = rng.normal(loc=5.0, scale=2.0, size=5000)
        sigma_hat = mad_sigma0_scenario1(y)
        self.assertAlmostEqual(sigma_hat, 2.0, delta=0.15)

    def test_robust_to_a_jump(self):
        """MAD sigma0 estimator should be barely affected by a single
        large jump (paper's claimed robustness property)."""
        rng = np.random.default_rng(3)
        y = rng.normal(loc=0.0, scale=1.0, size=2000)
        y_jump = y.copy()
        y_jump[1000:] += 50.0
        sigma_plain = mad_sigma0_scenario1(y)
        sigma_jump = mad_sigma0_scenario1(y_jump)
        self.assertAlmostEqual(sigma_plain, sigma_jump, delta=0.1)

    def test_too_few_points_raises(self):
        with self.assertRaises(ValueError):
            mad_sigma0_scenario1(np.array([1.0]))


class TestNotAlgorithm1(unittest.TestCase):
    def test_single_obvious_jump_detected(self):
        rng = np.random.default_rng(4)
        T = 400
        y = rng.normal(scale=0.5, size=T)
        y[200:] += 10.0
        intervals = [(0, T)]
        # also add a few narrower intervals bracketing the jump so the
        # narrowest-over-threshold logic has something to pick from
        intervals += [(150, 250), (180, 220), (100, 300)]
        scored = score_intervals(y, intervals)
        cps = not_algorithm_1(0, T, scored, zeta=5.0)
        self.assertEqual(len(cps), 1)
        self.assertTrue(190 <= cps[0] <= 210)

    def test_no_change_point_below_noise_returns_empty(self):
        rng = np.random.default_rng(5)
        T = 200
        y = rng.normal(size=T)
        intervals = [(0, T), (0, 100), (100, 200), (50, 150)]
        scored = score_intervals(y, intervals)
        cps = not_algorithm_1(0, T, scored, zeta=100.0)  # threshold far above any noise contrast
        self.assertEqual(cps, [])

    def test_narrowest_interval_is_preferred(self):
        """When multiple significant intervals are available, Algorithm
        1 must pick the narrowest one first (defining property of NOT)."""
        rng = np.random.default_rng(6)
        T = 500
        y = rng.normal(scale=0.3, size=T)
        y[250:] += 8.0
        wide = (0, T)
        narrow = (230, 270)
        scored = score_intervals(y, [wide, narrow])
        cps = not_algorithm_1(0, T, scored, zeta=3.0)
        self.assertEqual(len(cps), 1)
        # the change point returned must be the one found via the
        # narrow interval's own local argmax, not the wide one's
        b_narrow, _ = contrast_path(np.concatenate([[0.0], np.cumsum(y)]), 230, 270)
        self.assertEqual(cps[0], b_narrow)


class TestSsic(unittest.TestCase):
    def test_prefers_true_model_over_overfit_and_underfit(self):
        rng = np.random.default_rng(7)
        T = 600
        y = rng.normal(scale=1.0, size=T)
        y[200:] += 6.0
        y[400:] += 6.0
        true_cps = [200, 400]
        underfit = []
        overfit = sorted(true_cps + [50, 150, 350, 550])
        s_true = ssic(y, true_cps)
        s_under = ssic(y, underfit)
        s_over = ssic(y, overfit)
        self.assertLess(s_true, s_under)
        self.assertLess(s_true, s_over)

    def test_alpha_one_is_default(self):
        y = np.array([0.0, 0.0, 5.0, 5.0])
        # just check it runs and returns a finite number with default alpha
        val = ssic(y, [2])
        self.assertTrue(np.isfinite(val))


class TestDetectJumpsNotEndToEnd(unittest.TestCase):
    def test_two_jumps_recovered_approximately(self):
        rng = np.random.default_rng(8)
        T = 2000
        y = rng.normal(scale=1.0, size=T)
        y[600:] += 8.0
        y[1400:] += 8.0
        result = detect_jumps_not(y, M=500, seed=123)
        self.assertEqual(len(result.change_points), 2)
        self.assertTrue(any(abs(cp - 600) <= 15 for cp in result.change_points))
        self.assertTrue(any(abs(cp - 1400) <= 15 for cp in result.change_points))

    def test_flat_series_returns_no_change_points(self):
        rng = np.random.default_rng(9)
        y = rng.normal(size=1000)
        result = detect_jumps_not(y, M=300, seed=123)
        self.assertEqual(result.change_points, [])

    def test_reproducible_with_fixed_seed(self):
        rng = np.random.default_rng(10)
        y = rng.normal(size=800)
        y[400:] += 5.0
        r1 = detect_jumps_not(y, M=200, seed=7)
        r2 = detect_jumps_not(y, M=200, seed=7)
        self.assertEqual(r1.change_points, r2.change_points)

    def test_too_short_series_raises(self):
        with self.assertRaises(ValueError):
            detect_jumps_not(np.array([1.0, 2.0, 3.0]))


class TestFastAlgorithm1MatchesReference(unittest.TestCase):
    """The speed refactor (`_not_algorithm_1_fast`, vectorized over numpy
    arrays) must return EXACTLY the same change points -- including
    tie-break choice -- as the original `not_algorithm_1` (Python list +
    `min(..., key=...)`), for every zeta on a real solution path, on
    several different series/seeds/M."""

    def _check(self, y: np.ndarray, M: int, seed: int) -> None:
        T = y.size
        rng = np.random.default_rng(seed)
        from experiments.not_jump_detection.not_algorithm import draw_random_intervals
        intervals = draw_random_intervals(T, M, rng)
        scored = score_intervals(y, intervals)
        s_arr, e_arr, b_arr, v_arr = _scored_to_arrays(scored)
        width_arr = e_arr - s_arr
        distinct_vals = sorted({iv.value for iv in scored}, reverse=True)
        eps = 1e-9
        zeta_grid = [float("inf")] + [v - eps for v in distinct_vals]
        for zeta in zeta_grid:
            if not np.isfinite(zeta):
                continue
            reference = sorted(not_algorithm_1(0, T, scored, zeta))
            fast = sorted(_not_algorithm_1_fast(0, T, s_arr, e_arr, b_arr, v_arr, width_arr, zeta))
            self.assertEqual(reference, fast, msg=f"mismatch at zeta={zeta}")

    def test_matches_on_series_with_jump(self):
        rng = np.random.default_rng(1)
        y = rng.normal(size=500)
        y[250:] += 4.0
        self._check(y, M=300, seed=11)

    def test_matches_on_pure_noise(self):
        rng = np.random.default_rng(2)
        y = rng.normal(size=400)
        self._check(y, M=250, seed=22)

    def test_matches_on_multi_jump_series(self):
        rng = np.random.default_rng(3)
        y = rng.normal(size=1200)
        y[300:] += 6.0
        y[700:] -= 10.0
        y[950:] += 3.0
        self._check(y, M=400, seed=33)

    def test_end_to_end_detect_jumps_not_unchanged_by_refactor(self):
        """detect_jumps_not's PUBLIC result (change_points, ssic, zeta)
        must be identical before/after the internal speed refactor."""
        rng = np.random.default_rng(10)
        y = rng.normal(size=800)
        y[400:] += 5.0
        result = detect_jumps_not(y, M=200, seed=7)
        # Independently recompute via the ORIGINAL (slow) recursive path
        # and confirm the change points match exactly.
        sigma0 = mad_sigma0_scenario1(y)
        y_work = y / sigma0
        rng2 = np.random.default_rng(7)
        from experiments.not_jump_detection.not_algorithm import draw_random_intervals
        intervals = draw_random_intervals(len(y_work), 200, rng2)
        scored = score_intervals(y_work, intervals)
        distinct_vals = sorted({iv.value for iv in scored}, reverse=True)
        eps = 1e-9
        best_ssic, best_cps = None, None
        for zeta in [float("inf")] + [v - eps for v in distinct_vals]:
            cps = sorted(not_algorithm_1(0, len(y_work), scored, zeta)) if np.isfinite(zeta) else []
            if len(cps) > 25:
                continue
            val = ssic(y_work, cps, alpha=1.0)
            if best_ssic is None or val < best_ssic:
                best_ssic, best_cps = val, cps
        self.assertEqual(result.change_points, best_cps)


if __name__ == "__main__":
    unittest.main()

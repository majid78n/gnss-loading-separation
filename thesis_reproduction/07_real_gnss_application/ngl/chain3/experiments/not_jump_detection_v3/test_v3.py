r"""
Unit tests for experiments/not_jump_detection_v3.

Run with:
    C:\Python313\python.exe -m unittest experiments.not_jump_detection_v3.test_v3 -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from experiments.not_jump_detection_v3.config import V3Config
from experiments.not_jump_detection_v3.merge import merge_new_into_existing
from experiments.not_jump_detection_v3.model import fit_joint_model, leave_one_out_delta_bic
from experiments.not_jump_detection_v3.iterate import run_iterative_pipeline


def _synthetic_series(seed=0, n=3000, jumps=((1000, 30.0), (2000, -20.0))):
    rng = np.random.default_rng(seed)
    t = np.linspace(2000.0, 2010.0, n)
    y = 2.0 + 1.5 * t + 3.0 * np.sin(2 * np.pi * t) + 1.0 * np.cos(4 * np.pi * t)
    y += rng.normal(scale=0.8, size=n)
    for idx, mag in jumps:
        y[idx:] += mag
    date = np.datetime64("2000-01-01") + np.round((t - 2000.0) * 365.25).astype("timedelta64[D]")
    return t, date, y


class TestJointModel(unittest.TestCase):
    def test_recovers_known_steps_and_background_no_noise(self):
        n = 2000
        t = np.linspace(2000.0, 2010.0, n)
        y = 1.0 + 2.0 * t + 3.0 * np.sin(2 * np.pi * t) + 0.5 * np.cos(4 * np.pi * t)
        y[800:] += 15.0
        y[1500:] += -8.0
        fit = fit_joint_model(t, y, [800, 1500], robust=False)
        self.assertAlmostEqual(fit.beta0, 1.0, places=3)
        self.assertAlmostEqual(fit.beta1, 2.0, places=3)
        self.assertAlmostEqual(fit.jumps_mm[800], 15.0, places=3)
        self.assertAlmostEqual(fit.jumps_mm[1500], -8.0, places=3)
        np.testing.assert_allclose(fit.residual_mm, 0.0, atol=1e-8)

    def test_joint_fit_removes_bias_that_background_only_fit_would_have(self):
        """The whole point of Version 3: fitting background+step jointly
        should NOT let the step bias beta1, unlike fitting background
        alone on step-containing data would."""
        t, date, y = _synthetic_series(jumps=((1500, 60.0),))
        # background-only (no step) fit is biased by the big step:
        no_step_fit = fit_joint_model(t, y, [], robust=False)
        joint_fit = fit_joint_model(t, y, [1500], robust=False)
        # true beta1 = 1.5
        self.assertLess(abs(joint_fit.beta1 - 1.5), abs(no_step_fit.beta1 - 1.5))


class TestLeaveOneOutBic(unittest.TestCase):
    def test_prefers_true_step_in_presence_of_other_confirmed_steps(self):
        t, date, y = _synthetic_series(jumps=((1000, 30.0), (2000, -20.0)))
        # test candidate 2000 given 1000 already confirmed
        delta = leave_one_out_delta_bic(t, y, [1000], 2000)
        self.assertGreater(delta, 10.0)

    def test_low_evidence_for_a_non_step_point(self):
        t, date, y = _synthetic_series(jumps=((1000, 30.0),))
        delta = leave_one_out_delta_bic(t, y, [1000], 1500)  # no real step at 1500
        self.assertLess(delta, 10.0)


class TestMerge(unittest.TestCase):
    def test_close_candidate_merged_not_duplicated(self):
        date = np.datetime64("2010-01-01") + np.arange(500).astype("timedelta64[D]")
        merged, new = merge_new_into_existing([100], [105], date, tolerance_days=45)
        self.assertEqual(merged, [100])
        self.assertEqual(new, [])

    def test_far_candidate_kept_as_new(self):
        date = np.datetime64("2010-01-01") + np.arange(500).astype("timedelta64[D]")
        merged, new = merge_new_into_existing([100], [400], date, tolerance_days=45)
        self.assertEqual(merged, [100, 400])
        self.assertEqual(new, [400])


class TestIterativePipelineEndToEnd(unittest.TestCase):
    def test_recovers_two_real_jumps_and_converges(self):
        t, date, y = _synthetic_series(seed=5, jumps=((1000, 30.0), (2000, -20.0)))
        cfg = V3Config(M_intervals=300, max_iterations=6)
        result = run_iterative_pipeline(t, date, y, cfg)
        confirmed_idx = sorted(m.candidate_index for m in result.final_metrics if m.accepted)
        self.assertTrue(any(abs(c - 1000) <= 10 for c in confirmed_idx))
        self.assertTrue(any(abs(c - 2000) <= 10 for c in confirmed_idx))
        self.assertLessEqual(result.n_iterations_used, 7)

    def test_no_jump_series_confirms_nothing(self):
        rng = np.random.default_rng(9)
        t = np.linspace(2000.0, 2010.0, 2000)
        y = 1.0 + 0.5 * t + 2.0 * np.sin(2 * np.pi * t) + rng.normal(scale=0.5, size=t.size)
        date = np.datetime64("2000-01-01") + np.arange(2000).astype("timedelta64[D]")
        cfg = V3Config(M_intervals=300, max_iterations=4)
        result = run_iterative_pipeline(t, date, y, cfg)
        confirmed_idx = [m.candidate_index for m in result.final_metrics if m.accepted]
        self.assertEqual(confirmed_idx, [])


if __name__ == "__main__":
    unittest.main()

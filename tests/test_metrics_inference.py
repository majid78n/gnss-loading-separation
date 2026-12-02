import numpy as np
import pandas as pd

from loadsep.evaluation.metrics import agreement_class, stats_vs
from loadsep.inference.separate import normalize_observed, place_on_calendar


def test_stats_vs_known_values():
    t = np.arange(400.0)
    ref = np.sin(2 * np.pi * t / 50)
    est = 0.5 * ref + 3.0                       # perfect correlation, half amplitude, offset removed by centring
    s = stats_vs(est[None], ref[None])
    assert s["n"][0] == 400
    np.testing.assert_allclose(s["r"][0], 1.0, atol=1e-12)
    np.testing.assert_allclose(s["std_ratio"][0], 0.5, atol=1e-12)
    np.testing.assert_allclose(s["rel_rmse"][0], 0.5, atol=1e-12)


def test_stats_vs_requires_overlap():
    a = np.full((1, 100), np.nan); a[0, :20] = 1.0 + np.arange(20)
    assert np.isnan(stats_vs(a, a)["r"][0])


def test_agreement_classes():
    c = agreement_class([0.8, 0.6, 0.8, 0.65], [0.5, 0.9, 0.75, 0.75], "HYDL")
    assert list(c) == ["good", "moderate", "moderate", "moderate"]
    assert agreement_class([0.65], [0.75], "NTOL")[0] == "good"
    assert agreement_class([np.nan], [np.nan], "NTAL")[0] == "poor"


def test_place_on_calendar_and_normalization():
    dates = pd.to_datetime(["1999-12-31", "2000-01-01", "2000-01-03", "2000-01-03"])
    x, m = place_on_calendar(dates, [9.0, 1.0, 2.0, 5.0], n_days=5)
    assert m.tolist() == [True, False, True, False, False]
    assert x[2] == 5.0                                   # duplicate day: last value kept
    xn, sd, xc = normalize_observed(x[None], m[None])
    obs = np.array([1.0, 5.0])
    np.testing.assert_allclose(sd[0, 0], obs.std() + 1e-6)
    assert xn[0, 1] == 0.0 and xn[0, 3] == 0.0           # gap days = station mean = 0 after centring

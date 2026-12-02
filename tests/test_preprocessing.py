import numpy as np
import pandas as pd

from loadsep.preprocessing import hampel_flags, robust_trajectory


def _synthetic(seed=0):
    d = pd.date_range("2003-01-01", "2012-12-31", freq="D")
    rng = np.random.default_rng(seed)
    dy = d.year + (d.dayofyear - 0.5) / 365.25
    t = np.asarray(dy - dy[0])
    season = 3.0 * np.sin(2 * np.pi * np.asarray(dy)) + 1.0 * np.cos(4 * np.pi * np.asarray(dy))
    step_date = pd.Timestamp("2008-06-15")
    y = 100.0 + 2.0 * t + season + 8.0 * (d >= step_date) + rng.normal(0, 1.0, len(d))
    out_idx = rng.choice(len(d), 30, replace=False)
    y[out_idx] += 40.0
    return d, y, season, step_date, out_idx


def test_step_trend_and_outliers_removed_seasonal_kept():
    d, y, season, step, out_idx = _synthetic()
    ser, info = robust_trajectory(d, y, [step])
    assert info["status"] == "ok" and info["n_steps"] == 1
    assert info["n_outliers"] >= 25                    # the large spikes are found
    assert not set(d[out_idx]) & set(ser.index[np.abs(ser.values) > 20])
    resid = ser.values - pd.Series(season, index=d).reindex(ser.index).values
    assert abs(np.mean(resid)) < 0.2 and np.std(resid) < 1.3   # trend, step and mean gone; seasonal kept
    assert abs(info["trend_mm_per_yr"] - 2.0) < 0.05


def test_selection_criteria():
    d, y, *_ = _synthetic()
    keep = np.arange(len(d)) % 3 == 0                    # 33 % completeness
    ser, info = robust_trajectory(d[keep], y[keep])
    assert ser is None and info["status"] == "fails selection criteria"
    ser, info = robust_trajectory(d[:200], y[:200])
    assert ser is None and info["status"].startswith("too few epochs")


def test_hampel_flags_isolated_spike():
    r = np.zeros(50) + np.random.default_rng(0).normal(0, 0.1, 50)
    r[20] = 5
    f = hampel_flags(r)
    assert f[20] and f.sum() <= 3

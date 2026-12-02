import numpy as np

from loadsep.noise import NoiseParams, expected_sample_variance, powerlaw_impulse, simulate, theoretical_psd


def test_impulse_response():
    h = powerlaw_impulse(0.5, 5)
    np.testing.assert_allclose(h, [1, 0.5, 0.375, 0.3125, 0.2734375])
    np.testing.assert_allclose(powerlaw_impulse(0.0, 4), [1, 0, 0, 0])


def test_expected_variance_matches_thesis_validation():
    """The independent validation of the thesis noise cube reports E[s^2] = 40.37 mm^2 (std 6.353 mm) for an
    8,401-day record with the cube's parameters and T0 = 1000 d."""
    v = expected_sample_variance(8401, NoiseParams())
    assert abs(v - 40.37) < 0.05
    assert abs(np.sqrt(v) - 6.353) < 0.005


def test_simulation_statistics():
    p = NoiseParams()
    x = simulate(400, 8401, p, rng=0)
    s = x.std(1)  # population std after removing the own mean
    assert abs(np.sqrt((s ** 2).mean()) - np.sqrt(expected_sample_variance(8401, p))) < 0.25
    w, pl = simulate(50, 1000, p, rng=1, return_parts=True)
    assert abs(w.std() - p.sigma_d_mm * np.sqrt(p.phi_w)) < 0.05


def test_reproducible_and_independent_streams():
    a = simulate(2, 500, rng=np.random.default_rng([0, 7]))
    b = simulate(2, 500, rng=np.random.default_rng([0, 7]))
    c = simulate(2, 500, rng=np.random.default_rng([0, 8]))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_psd_slope_is_kappa():
    p = NoiseParams(phi_w=0.0, phi_pl=1.0)
    f = np.array([1.0, 2.0])
    slope = np.log(theoretical_psd(f[1:], p) / theoretical_psd(f[:1], p)) / np.log(2.0)
    assert abs(slope[0] - (-2 * p.d)) < 0.01

"""White + power-law noise in Hector's driving-noise convention.

    n_t = sigma_d * ( sqrt(phi_w) * w_t + sqrt(phi_pl) * (h * v)_t )

  w, v  independent standard Gaussian white noise;
  h     impulse response of the fractional integrator (1 - B)^-d:  h_0 = 1, h_k = h_{k-1} (d + k - 1) / k;
  d     fractional-differencing parameter, d = -kappa / 2 (kappa = spectral index, -1 = flicker noise);
  T0    filter warm-up in days (Hector's `TimeNoiseStart`): the power-law filter starts T0 days before the first
        returned epoch.

IMPORTANT - provenance. The thesis noise cube (Noise_1deg_Hector_direct.nc) was generated with the external
program Hector 2.1; that generation script was NOT recovered. This module is a RE-IMPLEMENTATION of the recipe that
the independent validation (thesis App. A; thesis_reproduction/02_noise_generation/noise_direct_1deg_analysis.py)
found to be statistically indistinguishable from the cube: d = 0.48, phi_w = 0.292, phi_pl = 0.708,
sigma_d = 4.32 mm, T0 = 1000 d. It reproduces the statistics of the thesis noise, not its random numbers.

The implementation (FFT convolution of a length N + T0 filter) is the same as `simulate()` in that validation script.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DT_YEARS = 1.0 / 365.25


@dataclass
class NoiseParams:
    """Defaults = parameters stored in the attributes of the thesis noise cube (see docs/method.md, noise)."""
    d: float = 0.48            #: fractional-differencing parameter (kappa = -2 d = -0.96)
    phi_w: float = 0.292       #: white fraction of the DRIVING variance (not of the realised variance)
    phi_pl: float = 0.708      #: power-law fraction of the driving variance
    sigma_d_mm: float = 4.32   #: driving-noise standard deviation, mm
    warmup_days: int = 1000    #: T0

    def validate(self):
        if self.d < 0:
            raise ValueError("d must be >= 0 (d = -kappa/2)")
        if abs(self.phi_w + self.phi_pl - 1) > 1e-6:
            raise ValueError("phi_w + phi_pl must equal 1")
        if self.sigma_d_mm <= 0 or self.warmup_days < 0:
            raise ValueError("sigma_d_mm must be > 0 and warmup_days >= 0")


def powerlaw_impulse(d: float, m: int) -> np.ndarray:
    """First m coefficients of (1 - B)^-d."""
    h = np.empty(m)
    h[0] = 1.0
    k = np.arange(1, m)
    h[1:] = np.cumprod((d + k - 1) / k)
    return h


def simulate(n_series: int, n_days: int, params: NoiseParams = NoiseParams(), rng=None,
             return_parts: bool = False):
    """Independent noise series, shape (n_series, n_days), in millimetres.
    With return_parts=True returns (white, powerlaw) separately (their sum is the noise)."""
    params.validate()
    rng = np.random.default_rng(rng)
    T0 = int(params.warmup_days)
    m = n_days + T0
    h = powerlaw_impulse(params.d, m)
    nf = 1 << int(np.ceil(np.log2(2 * m)))
    H = np.fft.rfft(h, nf)
    W = rng.standard_normal((n_series, n_days)) * params.sigma_d_mm * np.sqrt(params.phi_w)
    P = np.empty((n_series, n_days))
    step = max(1, int(2e8 // (16 * nf)))  # memory guard
    for i in range(0, n_series, step):
        V = rng.standard_normal((min(step, n_series - i), m))
        P[i:i + step] = (np.fft.irfft(np.fft.rfft(V, nf, axis=1) * H, nf, axis=1)[:, T0:m]
                         * params.sigma_d_mm * np.sqrt(params.phi_pl))
    return (W, P) if return_parts else W + P


def theoretical_psd(f_cpy: np.ndarray, params: NoiseParams = NoiseParams()) -> np.ndarray:
    """One-sided stationary PSD [mm^2 / cpy] of the model, f in cycles per year (dt = 1 day)."""
    sw2 = params.sigma_d_mm ** 2 * params.phi_w
    sd2 = params.sigma_d_mm ** 2 * params.phi_pl
    return 2 * DT_YEARS * (sw2 + sd2 / (2 * np.sin(np.pi * f_cpy * DT_YEARS)) ** (2 * params.d))


def expected_sample_variance(n_days: int, params: NoiseParams = NoiseParams()) -> float:
    """Expected variance (mm^2) of one realisation of length n_days after removing its own mean, including the
    warm-up T0 (exact for the finite filter). For the defaults and 8,401 days: about 40.4 mm^2 (std 6.35 mm)."""
    T0, N = int(params.warmup_days), n_days
    h = powerlaw_impulse(params.d, N + T0)
    # power-law part p_t = sum_{j=0}^{t+T0} h_j v_{t+T0-j}; var of p_t - mean_t(p) computed through the
    # contribution of every innovation v_k (k = 0 .. N+T0-1).
    K = N + T0
    G = np.zeros((K,))
    S = np.zeros((K,))
    for k in range(K):  # O(K) loop with vectorised inner sums
        t = np.arange(max(0, k - T0), N)             # output epochs influenced by v_k
        if t.size == 0:
            continue
        coeff = h[t + T0 - k]
        G[k] = np.sum(coeff ** 2)
        S[k] = np.sum(coeff)
    var_pl = (G.sum() - (S ** 2).sum() / N) / N
    var_w = (N - 1) / N
    return params.sigma_d_mm ** 2 * (params.phi_w * var_w + params.phi_pl * var_pl)

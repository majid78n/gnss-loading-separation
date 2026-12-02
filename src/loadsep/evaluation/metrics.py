"""Comparison statistics and agreement classes (thesis Sect. 2.4).

stats_vs      per station, over common days (>= 30), both series centred: n, Pearson r, RMSE, relative RMSE
              (= RMSE / std(reference)); plus the std (amplitude) ratio std(estimate) / std(reference).
agreement_class  good / moderate / poor:
              HYDL, NTAL: good r > 0.7 and rel. RMSE < 0.7; moderate r > 0.5 and rel. RMSE < 1.0; else poor
              NTOL:       good r > 0.6 and rel. RMSE < 0.8; moderate r > 0.4 and rel. RMSE < 1.0; else poor
Origin: `stats_vs` of run_real_gnss_separation_2models.py (unchanged; std ratio added) and the class rule of
plot_tier_examples_3x3_final_v3.py.
"""
from __future__ import annotations

import warnings

import numpy as np

MIN_OVERLAP_DAYS = 30

THRESHOLDS = {"NTAL": ((0.7, 0.7), (0.5, 1.0)), "HYDL": ((0.7, 0.7), (0.5, 1.0)), "NTOL": ((0.6, 0.8), (0.4, 1.0))}


def stats_vs(pred: np.ndarray, ref: np.ndarray, min_n: int = MIN_OVERLAP_DAYS) -> dict:
    """pred, ref: (S, T) arrays with NaN where missing. Returns dict of (S,) arrays: n, r, rmse, rel_rmse, std_ratio."""
    pred, ref = np.atleast_2d(pred), np.atleast_2d(ref)
    ok = np.isfinite(pred) & np.isfinite(ref)
    n = ok.sum(1)
    p = np.where(ok, pred, np.nan); r = np.where(ok, ref, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        p = p - np.nanmean(p, 1, keepdims=True); r = r - np.nanmean(r, 1, keepdims=True)
        sp, sr = np.sqrt(np.nanmean(p ** 2, 1)), np.sqrt(np.nanmean(r ** 2, 1))
        corr = np.nanmean(p * r, 1) / (sp * sr)
        rms = np.sqrt(np.nanmean((p - r) ** 2, 1))
        rel = rms / sr
        ratio = sp / sr
    bad = (n < min_n) | (sp == 0) | (sr == 0)
    for a in (corr, rms, rel, ratio):
        a[bad] = np.nan
    return dict(n=n, r=corr, rmse=rms, rel_rmse=rel, std_ratio=ratio)


def agreement_class(r, rel_rmse, component: str) -> np.ndarray:
    """Array of 'good' / 'moderate' / 'poor' (NaN statistics -> 'poor')."""
    (g_r, g_e), (m_r, m_e) = THRESHOLDS[component]
    r, e = np.asarray(r, float), np.asarray(rel_rmse, float)
    with np.errstate(invalid="ignore"):
        good = (r > g_r) & (e < g_e)
        mod = ~good & (r > m_r) & (e < m_e)
    return np.where(good, "good", np.where(mod, "moderate", "poor"))

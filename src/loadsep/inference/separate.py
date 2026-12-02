"""Separation of real GNSS vertical series (with gaps) with a trained PatchFormer.

Thesis reference: Sect. 2.4 (application to real data).
Origin: `separate_grid` in thesis_reproduction/04_model/run_real_gnss_separation_2models.py (the function used for
every real-data result of the thesis); the computation is unchanged.

Per station, with m = observation mask and x the series in mm:
    mu = mean of x over observed days
    xc = x - mu on observed days, 0 on gap days            (gap days are set to the station mean)
    sd = sqrt( sum(xc^2) / n_observed ) + 1e-6              (std over observed days)
    y  = model(xc / sd) * sd                                (mm)
    y  = NaN on gap days                                    (estimates exist only where the station observed)

The input must lie on the calendar the model was trained on (thesis checkpoint: 2000-01-01 ... 2022-12-31,
8,401 days; see `place_on_calendar`). Because unobserved days enter as zeros, the amplitude of the estimates
depends on how much of the window is observed (thesis Sect. 4.3, Table 4.3).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from ..constants import SOURCES, THESIS_N_DAYS, THESIS_START, daily_axis


def place_on_calendar(dates, values, start: str = THESIS_START, n_days: int = THESIS_N_DAYS):
    """Put one daily series on the model calendar.
    dates  : anything pandas can parse; one value per day (duplicates: last kept)
    values : same length, mm
    Returns (x (n_days,) float64 with NaN on gaps, mask (n_days,) bool). Days outside the window are dropped."""
    s = pd.Series(np.asarray(values, float), index=pd.to_datetime(dates).normalize())
    s = s[~s.index.duplicated(keep="last")].dropna()
    s = s.reindex(daily_axis(start, n_days))
    x = s.to_numpy(float)
    return x, np.isfinite(x)


def normalize_observed(x: np.ndarray, m: np.ndarray):
    """x (S, T) mm (NaN allowed), m (S, T) bool -> (xn (S, T), sd (S, 1), xc (S, T))."""
    x = np.nan_to_num(x).astype(np.float64)
    n = m.sum(1, keepdims=True)
    if np.any(n == 0):
        raise ValueError("a station has no observed day in the window")
    mu = (x * m).sum(1, keepdims=True) / n
    xc = np.where(m, x - mu, 0.0)
    sd = np.sqrt((xc ** 2).sum(1, keepdims=True) / n) + 1e-6
    return xc / sd, sd, xc


@torch.no_grad()
def separate(model, x: np.ndarray, mask: np.ndarray, batch: int = 32, device: str = "cpu") -> np.ndarray:
    """x (S, T) mm, mask (S, T) bool -> estimates (S, 4, T) float32 mm, NaN on gap days.
    Channel order: NTAL, NTOL, HYDL, Noise."""
    x, mask = np.atleast_2d(x), np.atleast_2d(mask).astype(bool)
    S, T = mask.shape
    model = model.to(device).eval()
    out = np.full((S, len(SOURCES), T), np.nan, np.float32)
    for i in range(0, S, batch):
        xn, sd, _ = normalize_observed(x[i:i + batch], mask[i:i + batch])
        inp = torch.tensor(xn[:, None], dtype=torch.float32, device=device)
        pred = model(inp).cpu().numpy() * sd[:, None]
        pred[~np.broadcast_to(mask[i:i + batch, None], pred.shape)] = np.nan
        out[i:i + batch] = pred
    return out


def separate_table(model, df: pd.DataFrame, station_col="station", date_col="date", value_col="up_mm",
                   start: str = THESIS_START, n_days: int = THESIS_N_DAYS, batch: int = 32, device: str = "cpu"):
    """Long table (station, date, up_mm) -> long table with columns NTAL_mm, NTOL_mm, HYDL_mm, Noise_mm on the
    observed days. Convenience wrapper around `place_on_calendar` + `separate`."""
    stations = list(pd.unique(df[station_col]))
    X = np.empty((len(stations), n_days)); M = np.zeros((len(stations), n_days), bool)
    for k, s in enumerate(stations):
        g = df[df[station_col] == s]
        X[k], M[k] = place_on_calendar(g[date_col], g[value_col], start, n_days)
    P = separate(model, X, M, batch, device)
    days = daily_axis(start, n_days)
    rows = []
    for k, s in enumerate(stations):
        obs = M[k]
        part = pd.DataFrame({station_col: s, date_col: days[obs], value_col: X[k, obs]})
        for j, src in enumerate(SOURCES):
            part[f"{src}_mm"] = P[k, j, obs]
        rows.append(part)
    return pd.concat(rows, ignore_index=True)

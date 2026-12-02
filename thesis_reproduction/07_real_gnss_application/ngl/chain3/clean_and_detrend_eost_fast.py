r"""
clean_and_detrend_eost_fast.py

Two-stage cleaning of the offset-fixed "up" series in
G:\ESMGFZ\Common_with_EOST_Fast (<STA>_up_v3_corrected.csv, column
`corrected_mm` = original GNSS up series with the jump/offset component
already removed), writing one cleaned+detrended CSV per station to
G:\ESMGFZ\NGL_Cleaned_Data.

Methodology ported from the validated, already-developed NGL_Data pipeline
(same robust-fitting machinery as detrend_stations.py / outlier_fix_stations.py
in G:\GNSS\NGL_Data), run in the order requested: outliers first, then trend.

STAGE 1 -- outlier removal (tiered agreement, same as outlier_fix_stations.py):
  screening fit (NEVER subtracted, only used to compute a clean residual):
      d(t) = intercept + annual(sin/cos) + semiannual(sin/cos) + noise
  fit via iterative MAD-trimmed least squares (k=4, max 8 iter).
  outlier = global_mad_flag(k=4) AND local_hampel_flag(+/-7d window, k=4,
            excluding already-global-flagged neighbors from the local
            baseline). Flagged points -> NaN in clean_up_mm (never deleted,
            never interpolated -- calendar stays continuous).

STAGE 2 -- detrend (same as detrend_stations.py), fit on the STAGE-1
cleaned series (NaNs excluded from the fit):
      d(t) = intercept + trend*t + annual(sin/cos) + semiannual(sin/cos) + noise
  robust MAD-trimmed fit (k=4, max 8 iter). ONLY intercept + trend are
  removed:
      detrend_up_mm = clean_up_mm - (intercept + trend*t)
  Annual/semiannual/seasonal content is estimated only to keep the fit
  well-conditioned and is deliberately NEVER subtracted -- it stays in
  detrend_up_mm exactly as requested.

Output per station: G:\ESMGFZ\NGL_Cleaned_Data\<STA>.csv with columns
    date, t_years, corrected_mm, clean_up_mm, outlier_up, detrend_up_mm

Plus a summary report:
    G:\ESMGFZ\NGL_Cleaned_Data\clean_detrend_summary.csv
"""
import csv
import os
import time

import numpy as np
import pandas as pd

INPUT_DIR = r"G:\ESMGFZ\Common_with_EOST_Fast"
OUTPUT_DIR = r"G:\ESMGFZ\NGL_Cleaned_Data"
SUMMARY_CSV = os.path.join(OUTPUT_DIR, "clean_detrend_summary.csv")

K_GLOBAL = 4.0
K_HAMPEL = 4.0
WINDOW_HALF = 7
MAX_ITER = 8
MIN_OBS = 200


# ---------------------------------------------------------------- Stage 1 --
def build_screen_design(tyear):
    return np.column_stack([
        np.ones_like(tyear),
        np.sin(2 * np.pi * tyear), np.cos(2 * np.pi * tyear),
        np.sin(4 * np.pi * tyear), np.cos(4 * np.pi * tyear),
    ])


def iterative_mad_fit_screen(y, A, k=K_GLOBAL, max_iter=MAX_ITER):
    mask = np.isfinite(y)
    coef = None
    for _ in range(max_iter):
        coef, *_ = np.linalg.lstsq(A[mask], y[mask], rcond=None)
        r = y - A @ coef
        med = np.median(r[mask])
        mad = 1.4826 * np.median(np.abs(r[mask] - med))
        mad = max(mad, 1e-12)
        new_mask = np.isfinite(y) & (np.abs(r - med) <= k * mad)
        if np.array_equal(new_mask, mask):
            break
        mask = new_mask
    r_fit = y - A @ coef
    med = np.median(r_fit[mask])
    mad = 1.4826 * np.median(np.abs(r_fit[mask] - med))
    mad = max(mad, 1e-12)
    global_mad_flag = np.isfinite(r_fit) & (np.abs(r_fit - med) > k * mad)
    return coef, r_fit, mask, global_mad_flag


def hampel_flags(r_fit, exclude_mask, window_half=WINDOW_HALF, k3=K_HAMPEL):
    r_fit = np.asarray(r_fit, dtype=float)
    window = 2 * window_half + 1
    exclude_mask = np.asarray(exclude_mask, dtype=bool)

    clean = np.where(exclude_mask, np.nan, r_fit)
    s_clean = pd.Series(clean)
    min_periods = max(1, window_half)
    med = s_clean.rolling(window, center=True, min_periods=min_periods).median()
    mad = 1.4826 * (s_clean - med).abs().rolling(window, center=True, min_periods=min_periods).median()
    thr = (k3 * mad).clip(lower=1e-9)
    diff_all = (pd.Series(r_fit) - med).abs()
    judged = (diff_all > thr).values
    no_clean_baseline = med.isna().values
    return np.where(no_clean_baseline, exclude_mask, judged)


# ---------------------------------------------------------------- Stage 2 --
def build_trend_design(tyear_rel):
    return np.column_stack([
        np.ones_like(tyear_rel), tyear_rel,
        np.sin(2 * np.pi * tyear_rel), np.cos(2 * np.pi * tyear_rel),
        np.sin(4 * np.pi * tyear_rel), np.cos(4 * np.pi * tyear_rel),
    ])


def iterative_mad_fit_trend(y, A, k=K_GLOBAL, max_iter=MAX_ITER):
    mask = np.isfinite(y)
    coef = None
    for _ in range(max_iter):
        coef, *_ = np.linalg.lstsq(A[mask], y[mask], rcond=None)
        r = y - A @ coef
        med = np.median(r[mask])
        mad = 1.4826 * np.median(np.abs(r[mask] - med))
        mad = max(mad, 1e-12)
        new_mask = np.isfinite(y) & (np.abs(r - med) <= k * mad)
        if np.array_equal(new_mask, mask):
            break
        mask = new_mask
    return coef, mask


def process_station(path, sta):
    df = pd.read_csv(path, parse_dates=["date"])
    n = len(df)
    if n < MIN_OBS:
        return None, dict(station=sta, status=f"skipped (only {n} obs, need >={MIN_OBS})")

    tyear = df["t_years"].values.astype(float)
    x_mm = df["corrected_mm"].values.astype(float)

    # ---- Stage 1: outlier removal ----
    A_screen = build_screen_design(tyear)
    coef_s, r_fit, conv_mask, gmad = iterative_mad_fit_screen(x_mm, A_screen)
    hflag = hampel_flags(r_fit, exclude_mask=gmad)
    outlier = np.isfinite(x_mm) & gmad & hflag

    clean = x_mm.copy()
    clean[outlier] = np.nan

    # ---- Stage 2: detrend (intercept + linear trend ONLY, on cleaned series) ----
    t_rel = tyear - tyear[0]
    A_trend = build_trend_design(t_rel)
    coef_t, mask_t = iterative_mad_fit_trend(clean, A_trend)
    trend_component = coef_t[0] + coef_t[1] * t_rel
    detrend = clean - trend_component   # seasonal (coef_t[2:6]) intentionally kept in

    out = pd.DataFrame({
        "date": df["date"],
        "t_years": tyear,
        "corrected_mm": x_mm,
        "clean_up_mm": clean,
        "outlier_up": outlier,
        "detrend_up_mm": detrend,
    })

    resid_t = clean - A_trend @ coef_t
    summary_row = dict(
        station=sta, status="ok", n_obs=n,
        n_outlier=int(outlier.sum()), pct_outlier=round(100 * outlier.sum() / n, 3),
        trend_mm_per_yr=round(float(coef_t[1]), 4),
        annual_amp_mm=round(float(np.hypot(coef_t[2], coef_t[3])), 4),
        semiannual_amp_mm=round(float(np.hypot(coef_t[4], coef_t[5])), 4),
        n_trimmed_trend_fit=int((~mask_t).sum()),
        rms_resid_mm=round(float(np.nanstd(resid_t[mask_t])), 4) if mask_t.any() else np.nan,
    )
    return out, summary_row


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    files = sorted(f for f in os.listdir(INPUT_DIR) if f.endswith("_up_v3_corrected.csv"))
    total = len(files)
    print(f"Found {total} offset-fixed stations in {INPUT_DIR}")

    summary_fields = ["station", "status", "n_obs", "n_outlier", "pct_outlier",
                       "trend_mm_per_yr", "annual_amp_mm", "semiannual_amp_mm",
                       "n_trimmed_trend_fit", "rms_resid_mm"]

    t0 = time.time()
    n_ok, n_skip, n_err = 0, 0, 0
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=summary_fields)
        writer.writeheader()
        for i, fname in enumerate(files, 1):
            sta = fname.replace("_up_v3_corrected.csv", "")
            path = os.path.join(INPUT_DIR, fname)
            try:
                out, summary_row = process_station(path, sta)
            except Exception as e:
                n_err += 1
                writer.writerow(dict(station=sta, status=f"ERROR: {type(e).__name__}: {e}"))
                continue

            if out is None:
                n_skip += 1
                writer.writerow({k: summary_row.get(k, "") for k in summary_fields})
                continue

            out.to_csv(os.path.join(OUTPUT_DIR, f"{sta}.csv"), index=False)
            writer.writerow({k: summary_row.get(k, "") for k in summary_fields})
            n_ok += 1

            if i % 500 == 0 or i == total:
                elapsed = time.time() - t0
                rate = i / elapsed if elapsed > 0 else 0
                eta = (total - i) / rate if rate > 0 else 0
                print(f"  {i}/{total} ({elapsed:.0f}s elapsed, {rate:.1f}/s, ~{eta:.0f}s remaining) "
                      f"ok={n_ok} skip={n_skip} err={n_err}", flush=True)

    print(f"\nDone in {time.time()-t0:.1f}s. ok={n_ok} skip={n_skip} err={n_err}")
    print(f"Cleaned+detrended stations: {OUTPUT_DIR}")
    print(f"Summary: {SUMMARY_CSV}")


if __name__ == "__main__":
    main()

r"""
add_residual_to_loadings.py

Adds a `residual_mm` column to every loading CSV in
G:\ESMGFZ\DAILY_VERTICAL_05deg\Interpolated_Loadings_to_Common_Stations
(<STA>_loadings_bicubic.csv), where:

    residual_mm = detrend_up_mm (cleaned+detrended GNSS up series,
                  G:\ESMGFZ\NGL_Cleaned_Data\<STA>.csv) - total_mm
                  (NTAL_mm + NTOL_mm + HYDL_mm, already summed in the
                  loadings file)

Joined on date, left join on the LOADING file's own calendar (2000-01-01 to
2022-12-31) -- so the loading file's row count/dates are unchanged. Any date
where the GNSS station has no cleaned/detrended value (outside its own
record span, or a Stage-1-flagged outlier) gets NaN for residual_mm (not
dropped, not filled).

Column appended in place to each
G:\ESMGFZ\DAILY_VERTICAL_05deg\Interpolated_Loadings_to_Common_Stations\<STA>_loadings_bicubic.csv.

Plus a summary report:
    G:\ESMGFZ\DAILY_VERTICAL_05deg\Interpolated_Loadings_to_Common_Stations\residual_summary.csv
"""
import csv
import os
import time

import numpy as np
import pandas as pd

LOADING_DIR = r"G:\ESMGFZ\DAILY_VERTICAL_05deg\Interpolated_Loadings_to_Common_Stations"
GNSS_DIR = r"G:\ESMGFZ\NGL_Cleaned_Data"
SUMMARY_CSV = os.path.join(LOADING_DIR, "residual_summary.csv")


def process_station(sta):
    load_path = os.path.join(LOADING_DIR, f"{sta}_loadings_bicubic.csv")
    gnss_path = os.path.join(GNSS_DIR, f"{sta}.csv")

    l = pd.read_csv(load_path, parse_dates=["date"])
    l = l.drop(columns=[c for c in ["residual_mm"] if c in l.columns])  # idempotent re-run

    if not os.path.exists(gnss_path):
        l["residual_mm"] = np.nan
        l.to_csv(load_path, index=False)
        return dict(station=sta, status="no_gnss_file", n_obs=len(l), n_with_gnss=0)

    g = pd.read_csv(gnss_path, parse_dates=["date"], usecols=["date", "detrend_up_mm"])
    merged = l.merge(g, on="date", how="left")
    merged["residual_mm"] = merged["detrend_up_mm"] - merged["total_mm"]
    merged = merged.drop(columns=["detrend_up_mm"])

    merged.to_csv(load_path, index=False)
    n_with = int(merged["residual_mm"].notna().sum())
    return dict(station=sta, status="ok", n_obs=len(merged), n_with_gnss=n_with,
                pct_with_gnss=round(100 * n_with / len(merged), 2),
                residual_rms_mm=round(float(np.nanstd(merged["residual_mm"])), 4))


def main():
    stations = sorted(f[:-len("_loadings_bicubic.csv")] for f in os.listdir(LOADING_DIR)
                       if f.endswith("_loadings_bicubic.csv"))
    total = len(stations)
    print(f"{total} stations in {LOADING_DIR}")

    summary_fields = ["station", "status", "n_obs", "n_with_gnss", "pct_with_gnss", "residual_rms_mm"]
    t0 = time.time()
    n_ok, n_missing, n_err = 0, 0, 0
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=summary_fields)
        writer.writeheader()
        for i, sta in enumerate(stations, 1):
            try:
                row = process_station(sta)
            except Exception as e:
                n_err += 1
                writer.writerow(dict(station=sta, status=f"ERROR: {type(e).__name__}: {e}"))
                continue
            if row["status"] == "no_gnss_file":
                n_missing += 1
            else:
                n_ok += 1
            writer.writerow({k: row.get(k, "") for k in summary_fields})

            if i % 1000 == 0 or i == total:
                elapsed = time.time() - t0
                rate = i / elapsed if elapsed > 0 else 0
                eta = (total - i) / rate if rate > 0 else 0
                print(f"  {i}/{total} ({elapsed:.0f}s elapsed, {rate:.1f}/s, ~{eta:.0f}s remaining) "
                      f"ok={n_ok} missing_gnss={n_missing} err={n_err}", flush=True)

    print(f"\nDone in {time.time()-t0:.1f}s. ok={n_ok} missing_gnss={n_missing} err={n_err}")
    print(f"Updated in place: {LOADING_DIR}")
    print(f"Summary: {SUMMARY_CSV}")


if __name__ == "__main__":
    main()

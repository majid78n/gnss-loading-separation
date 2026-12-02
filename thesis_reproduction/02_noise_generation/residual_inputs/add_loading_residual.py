r"""
add_loading_residual.py

Adds the sum-of-loadings residual to every station CSV already produced in
G:\ESMGFZ\NGL_Cleaned_Data (outlier-removed + detrended GNSS up series),
using the bicubic-interpolated NTAL+NTOL+HYDL loading series in
G:\ESMGFZ\DAILY_VERTICAL_05deg\Interpolated_Loadings_to_Common_Stations.

    total_loading_mm = NTAL_mm + NTOL_mm + HYDL_mm   (already summed as
                        'total_mm' in the loadings file)
    residual_mm       = detrend_up_mm - total_loading_mm

Joined on date (left join on the GNSS calendar, so the GNSS file's row
count/dates are unchanged). The loading grids only cover 2000-01-01 to
2022-12-31 -- any GNSS date outside that range gets NaN for
total_loading_mm/residual_mm (not dropped, not filled).

Two new columns are appended in place to each
G:\ESMGFZ\NGL_Cleaned_Data\<STA>.csv:
    total_loading_mm, residual_mm

Plus a summary report:
    G:\ESMGFZ\NGL_Cleaned_Data\loading_residual_summary.csv
"""
import csv
import os
import time

import numpy as np
import pandas as pd

GNSS_DIR = r"G:\ESMGFZ\NGL_Cleaned_Data"
LOADING_DIR = r"G:\ESMGFZ\DAILY_VERTICAL_05deg\Interpolated_Loadings_to_Common_Stations"
SUMMARY_CSV = os.path.join(GNSS_DIR, "loading_residual_summary.csv")


def process_station(sta):
    gnss_path = os.path.join(GNSS_DIR, f"{sta}.csv")
    load_path = os.path.join(LOADING_DIR, f"{sta}_loadings_bicubic.csv")

    g = pd.read_csv(gnss_path, parse_dates=["date"])
    if not os.path.exists(load_path):
        g["total_loading_mm"] = np.nan
        g["residual_mm"] = np.nan
        g.to_csv(gnss_path, index=False)
        return dict(station=sta, status="no_loading_file", n_obs=len(g), n_with_loading=0)

    l = pd.read_csv(load_path, parse_dates=["date"], usecols=["date", "total_mm"])
    merged = g.merge(l.rename(columns={"total_mm": "total_loading_mm"}), on="date", how="left")
    merged["residual_mm"] = merged["detrend_up_mm"] - merged["total_loading_mm"]

    merged.to_csv(gnss_path, index=False)
    n_with = int(merged["total_loading_mm"].notna().sum())
    return dict(station=sta, status="ok", n_obs=len(merged), n_with_loading=n_with,
                pct_with_loading=round(100 * n_with / len(merged), 2),
                residual_rms_mm=round(float(np.nanstd(merged["residual_mm"])), 4))


def main():
    stations = sorted(f[:-4] for f in os.listdir(GNSS_DIR)
                       if f.endswith(".csv") and f not in
                       ("clean_detrend_summary.csv", "loading_residual_summary.csv"))
    total = len(stations)
    print(f"{total} stations in {GNSS_DIR}")

    summary_fields = ["station", "status", "n_obs", "n_with_loading", "pct_with_loading", "residual_rms_mm"]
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
            if row["status"] == "no_loading_file":
                n_missing += 1
            else:
                n_ok += 1
            writer.writerow({k: row.get(k, "") for k in summary_fields})

            if i % 1000 == 0 or i == total:
                elapsed = time.time() - t0
                rate = i / elapsed if elapsed > 0 else 0
                eta = (total - i) / rate if rate > 0 else 0
                print(f"  {i}/{total} ({elapsed:.0f}s elapsed, {rate:.1f}/s, ~{eta:.0f}s remaining) "
                      f"ok={n_ok} missing_loading={n_missing} err={n_err}", flush=True)

    print(f"\nDone in {time.time()-t0:.1f}s. ok={n_ok} missing_loading={n_missing} err={n_err}")
    print(f"Updated in place: {GNSS_DIR}")
    print(f"Summary: {SUMMARY_CSV}")


if __name__ == "__main__":
    main()

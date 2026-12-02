# RECOVERED VERBATIM (last version) from Claude Code transcript G--GNSS/c645b73a-6516-4008-9726-f710a24dfaf6.jsonl at 2026-09-09T08:05:15.007Z UTC
# Not present on disk under its original path; preserved here as provenance evidence.
r"""
Fix NGL station-log-reported offsets (steps.txt flag==1: equipment/antenna/
receiver/radome/logfile changes) for every station in G:\NGL_09, writing
corrected series to G:\NGL_09\ReportedOffsetFixed.

Method (per station, per reported break date, processed in chronological
order so corrections cascade correctly):
  - pre level  = median of up to WINDOW obs strictly before the break date
                 (min MIN_OBS required)
  - post level = median of up to WINDOW obs on/after the break date
                 (min MIN_OBS required)
  - offset     = post_level - pre_level   (per component: east, north, up)
  - correction : subtract offset from every row on/after the break date
  - if either side has < MIN_OBS observations, the break is SKIPPED and
    logged (not enough data to estimate an offset reliably)

Only __east(m), _north(m), ____up(m) are corrected. __height(m) is
recomputed as u0(m) + corrected ____up(m) (verified identity in the raw
data, max residual ~5e-6 m). _e0(m)/_n0(m)/reflon are per-station constants,
left untouched. Latitude/longitude columns are left untouched (would need a
full ENU->geodetic reconversion, out of scope; downstream analysis uses the
east/north/up/height columns).

Raw files under G:\NGL_09 are never modified. Stations with zero applicable
(and successfully estimated) breaks are copied through unchanged.
"""
import csv
import os
import shutil
import sys
from datetime import datetime

import numpy as np
import pandas as pd

RAW_DIR = r"G:\NGL_09"
OUT_DIR = r"G:\NGL_09\ReportedOffsetFixed"
STEPS_PATH = r"G:\GNSS\NGL_Data\_meta\steps.txt"

WINDOW = 30      # NGL Phase03 "med" window convention
MIN_OBS = 5      # minimum obs required on each side to trust an offset estimate

HEADER_COLS = ['site', 'YYMMMDD', 'yyyy.yyyy', '__MJD', 'week', 'd', 'reflon',
               '_e0(m)', '__east(m)', '____n0(m)', '_north(m)', 'u0(m)',
               '____up(m)', '_ant(m)', 'sig_e(m)', 'sig_n(m)', 'sig_u(m)',
               '__corr_en', '__corr_eu', '__corr_nu', '_latitude(deg)',
               '_longitude(deg)', '__height(m)']

FMT = {
    'yyyy.yyyy': '{:.4f}', '__MJD': '{:d}', 'week': '{:d}', 'd': '{:d}',
    'reflon': '{:.1f}', '_e0(m)': '{:d}', '__east(m)': '{:.6f}',
    '____n0(m)': '{:d}', '_north(m)': '{:.6f}', 'u0(m)': '{:d}',
    '____up(m)': '{:.6f}', '_ant(m)': '{:.4f}', 'sig_e(m)': '{:.6f}',
    'sig_n(m)': '{:.6f}', 'sig_u(m)': '{:.6f}', '__corr_en': '{:.6f}',
    '__corr_eu': '{:.6f}', '__corr_nu': '{:.6f}', '_latitude(deg)': '{:.10f}',
    '_longitude(deg)': '{:.10f}', '__height(m)': '{:.5f}',
}


def parse_ngl_date(s):
    # format e.g. "07MAY08" -> yy, MON, dd ; pivot 50 -> 1900s/2000s
    yy = int(s[0:2])
    mon = s[2:5].title()
    dd = int(s[5:7])
    year = 2000 + yy if yy < 50 else 1900 + yy
    return datetime.strptime(f"{year}-{mon}-{dd:02d}", "%Y-%b-%d").date()


def load_steps(path):
    """station -> sorted list of (date, [event types]) for flag==1 rows."""
    by_station = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 4 or parts[2] != "1":
                continue
            sta, datestr = parts[0], parts[1]
            etype = parts[3]
            try:
                d = parse_ngl_date(datestr)
            except Exception:
                continue
            by_station.setdefault(sta, {}).setdefault(d, []).append(etype)
    out = {}
    for sta, dmap in by_station.items():
        out[sta] = sorted(dmap.items())  # list of (date, [types])
    return out


def process_station(sta, breaks, ledger_rows, skipped_rows):
    src = os.path.join(RAW_DIR, f"{sta}.tenv3")
    dst = os.path.join(OUT_DIR, f"{sta}.tenv3")

    if not breaks:
        shutil.copyfile(src, dst)
        return

    df = pd.read_csv(src, sep=r"\s+")
    if len(df.columns) != len(HEADER_COLS) or list(df.columns) != HEADER_COLS:
        # unexpected format -> don't touch, just copy through and flag
        shutil.copyfile(src, dst)
        skipped_rows.append([sta, "", "unexpected_column_layout", "", "", ""])
        return

    df["_date"] = [parse_ngl_date(s) for s in df["YYMMMDD"]]
    df = df.sort_values("_date").reset_index(drop=True)

    any_applied = False
    for bd, etypes in breaks:
        before = df["_date"] < bd
        after = df["_date"] >= bd
        n_before, n_after = int(before.sum()), int(after.sum())

        if n_before < MIN_OBS or n_after < MIN_OBS:
            skipped_rows.append([sta, bd.isoformat(), "insufficient_data",
                                  n_before, n_after, ";".join(etypes)])
            continue

        pre = df.loc[before].tail(WINDOW)
        post = df.loc[after].head(WINDOW)

        off_e = float(post["__east(m)"].median() - pre["__east(m)"].median())
        off_n = float(post["_north(m)"].median() - pre["_north(m)"].median())
        off_u = float(post["____up(m)"].median() - pre["____up(m)"].median())

        df.loc[after, "__east(m)"] -= off_e
        df.loc[after, "_north(m)"] -= off_n
        df.loc[after, "____up(m)"] -= off_u

        ledger_rows.append([sta, bd.isoformat(), ";".join(etypes),
                             len(pre), len(post),
                             round(off_e * 1000, 3), round(off_n * 1000, 3),
                             round(off_u * 1000, 3)])
        any_applied = True

    if not any_applied:
        shutil.copyfile(src, dst)
        return

    df["__height(m)"] = df["u0(m)"] + df["____up(m)"]
    df = df.drop(columns=["_date"])

    with open(dst, "w", newline="\n") as f:
        f.write(" ".join(HEADER_COLS) + "\n")
        for row in df.itertuples(index=False):
            vals = []
            for col, v in zip(HEADER_COLS, row):
                if col in ("__MJD", "week", "d", "_e0(m)", "____n0(m)", "u0(m)"):
                    vals.append(FMT[col].format(int(v)))
                else:
                    vals.append(FMT[col].format(float(v)))
            f.write(" ".join(vals) + "\n")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    steps = load_steps(STEPS_PATH)

    stations = sorted(f[:-6] for f in os.listdir(RAW_DIR) if f.endswith(".tenv3"))
    print(f"{len(stations)} stations to process; {len(steps)} have flag=1 log entries")

    ledger_rows = []
    skipped_rows = []
    n_err = 0
    for i, sta in enumerate(stations, 1):
        breaks = steps.get(sta, [])
        try:
            process_station(sta, breaks, ledger_rows, skipped_rows)
        except Exception as e:
            n_err += 1
            skipped_rows.append([sta, "", f"ERROR:{e}", "", "", ""])
            # fall back: ensure a copy exists in output
            try:
                shutil.copyfile(os.path.join(RAW_DIR, f"{sta}.tenv3"),
                                 os.path.join(OUT_DIR, f"{sta}.tenv3"))
            except Exception:
                pass
        if i % 500 == 0:
            print(f"  {i}/{len(stations)} done, {len(ledger_rows)} corrections applied so far, {n_err} errors")

    with open(os.path.join(OUT_DIR, "_correction_ledger.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["station", "break_date", "event_types", "n_pre_obs", "n_post_obs",
                    "offset_east_mm", "offset_north_mm", "offset_up_mm"])
        w.writerows(ledger_rows)

    with open(os.path.join(OUT_DIR, "_skipped_breaks.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["station", "break_date", "reason", "n_before", "n_after", "event_types"])
        w.writerows(skipped_rows)

    n_stations_corrected = len(set(r[0] for r in ledger_rows))
    print("=" * 60)
    print(f"stations processed:        {len(stations)}")
    print(f"stations with >=1 correction applied: {n_stations_corrected}")
    print(f"total offsets applied:      {len(ledger_rows)}")
    print(f"total breaks skipped:       {len(skipped_rows)}")
    print(f"errors:                     {n_err}")
    print(f"output dir:                 {OUT_DIR}")


if __name__ == "__main__":
    main()

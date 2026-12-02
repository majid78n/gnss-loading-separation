"""
Download NGL (Nevada Geodetic Laboratory) daily (24-hour) final GNSS position
time series (tenv3, IGS14 reference frame) for every station whose data
completeness exceeds a threshold.

Data sources (geodesy.unr.edu):
  - Station metadata (incl. NumSol, Dtbeg, Dtend) : NGLStationPages/DataHoldings.txt
  - Per-station daily final solution (tenv3)       : gps_timeseries/IGS20/tenv3/IGS20/{STA}.tenv3

"Completeness" is computed as:
    completeness = NumSol / (expected number of days in [Dtbeg, Dtend])

This is NOT provided directly by NGL - it is derived here from the metadata
file, consistent with how completeness/gap_fraction was computed in the
NGL_Data pipeline (see project memory: gap_fraction drives station tiering).

Usage:
    python download_ngl_completeness.py
    python download_ngl_completeness.py --threshold 0.9 --outdir "G:\\NGL_09"
    python download_ngl_completeness.py --limit 20          # quick test run
    python download_ngl_completeness.py --dry-run           # list only, no downloads
"""

import argparse
import io
import os
import sys
import time
import logging
from datetime import datetime

import requests
import pandas as pd

DATAHOLDINGS_URL = "https://geodesy.unr.edu/NGLStationPages/DataHoldings.txt"
TENV3_BASE_URL = "https://geodesy.unr.edu/gps_timeseries/IGS20/tenv3/IGS20"

DEFAULT_OUTDIR = r"G:\NGL_09"
DEFAULT_THRESHOLD = 0.9

COLUMNS = [
    "Sta", "Lat", "Long", "Hgt", "X", "Y", "Z",
    "Dtbeg", "Dtend", "Dtmod", "NumSol", "StaOrigName",
]


def fetch_data_holdings() -> pd.DataFrame:
    """Download and parse DataHoldings.txt into a DataFrame."""
    resp = requests.get(DATAHOLDINGS_URL, timeout=60)
    resp.raise_for_status()

    lines = resp.text.splitlines()
    header = lines[0]
    body = lines[1:]

    records = []
    for line in body:
        if not line.strip():
            continue
        # First 11 whitespace-separated fields are fixed; StaOrigName (12th)
        # may be absent or contain no further whitespace-splitting concerns.
        parts = line.split(None, 11)
        if len(parts) < 11:
            logging.warning("Skipping malformed line: %r", line)
            continue
        if len(parts) == 11:
            parts.append("")
        records.append(parts)

    df = pd.DataFrame(records, columns=COLUMNS)

    numeric_cols = ["Lat", "Long", "Hgt", "X", "Y", "Z", "NumSol"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["Dtbeg"] = pd.to_datetime(df["Dtbeg"], errors="coerce")
    df["Dtend"] = pd.to_datetime(df["Dtend"], errors="coerce")

    return df


def compute_completeness(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    span_days = (df["Dtend"] - df["Dtbeg"]).dt.days + 1
    df = df[span_days > 0]
    span_days = span_days[span_days > 0]
    df["span_days"] = span_days
    df["completeness"] = df["NumSol"] / df["span_days"]
    return df


def download_tenv3(sta: str, outdir: str, session: requests.Session, overwrite: bool) -> str:
    url = f"{TENV3_BASE_URL}/{sta}.tenv3"
    dest = os.path.join(outdir, f"{sta}.tenv3")

    if os.path.exists(dest) and not overwrite:
        return "skipped_exists"

    try:
        r = session.get(url, timeout=60)
    except requests.RequestException as e:
        return f"error:{e}"

    if r.status_code == 200 and r.content:
        with open(dest, "wb") as f:
            f.write(r.content)
        return "ok"
    return f"failed:http_{r.status_code}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                     help=f"Minimum completeness (default {DEFAULT_THRESHOLD})")
    ap.add_argument("--outdir", default=DEFAULT_OUTDIR,
                     help=f"Output directory (default {DEFAULT_OUTDIR})")
    ap.add_argument("--limit", type=int, default=None,
                     help="Only process the first N qualifying stations (for testing)")
    ap.add_argument("--sleep", type=float, default=0.2,
                     help="Seconds to sleep between downloads (be polite to the server)")
    ap.add_argument("--overwrite", action="store_true",
                     help="Re-download files that already exist")
    ap.add_argument("--dry-run", action="store_true",
                     help="Only compute and report the qualifying station list; do not download")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    os.makedirs(args.outdir, exist_ok=True)

    logging.info("Fetching station metadata from %s", DATAHOLDINGS_URL)
    df = fetch_data_holdings()
    logging.info("Parsed %d stations", len(df))

    df = compute_completeness(df)
    sel = df[df["completeness"] > args.threshold].sort_values("Sta")

    logging.info(
        "Stations with completeness > %.3f: %d / %d",
        args.threshold, len(sel), len(df),
    )

    meta_path = os.path.join(args.outdir, "_selected_stations.csv")
    sel.to_csv(meta_path, index=False)
    logging.info("Wrote selected-station metadata to %s", meta_path)

    if args.limit:
        sel = sel.head(args.limit)

    if args.dry_run:
        logging.info("Dry run - not downloading. First few stations:\n%s",
                      sel[["Sta", "Dtbeg", "Dtend", "NumSol", "completeness"]].head(20))
        return

    session = requests.Session()
    session.headers.update({"User-Agent": "ngl-completeness-downloader/1.0"})

    log_rows = []
    n = len(sel)
    for i, (_, row) in enumerate(sel.iterrows(), start=1):
        sta = row["Sta"]
        status = download_tenv3(sta, args.outdir, session, args.overwrite)
        log_rows.append({"station": sta, "completeness": row["completeness"], "status": status})
        logging.info("[%d/%d] %s -> %s", i, n, sta, status)
        time.sleep(args.sleep)

    log_df = pd.DataFrame(log_rows)
    log_path = os.path.join(args.outdir, "_download_log.csv")
    log_df.to_csv(log_path, index=False)

    ok = (log_df["status"] == "ok").sum()
    skipped = (log_df["status"] == "skipped_exists").sum()
    failed = len(log_df) - ok - skipped
    logging.info("Done. ok=%d skipped(existing)=%d failed=%d. Log: %s", ok, skipped, failed, log_path)


if __name__ == "__main__":
    main()

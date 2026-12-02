"""
add_eost_hydl_reference_columns.py

Adds 3 reference HYDL-Up columns to every *_source_separation.csv produced by
run_inference_local_transformer_pressure_location_ngl_cleaned.py, for later
comparison against this project's model-predicted HYDL column:

    ERA5_HYDL_up_mm    <- G:\\ESMGFZ\\EOST\\ERA5\\<STA>_*_NEU_daily.era5      (4th col, Up, mm)
    GLDAS2_HYDL_up_mm  <- G:\\ESMGFZ\\EOST\\GLDAS2\\<STA>_*_NEU_daily.gldas2  (4th col, Up, mm)
    MERRA2_HYDL_up_mm  <- G:\\ESMGFZ\\EOST\\Merra2\\<STA>_*_NEU_daily.merra2  (4th col, Up, mm)

EOST files are whitespace-separated, no header: MJD, North, East, Up (mm).
MJD values end in .50 (noon) -- floored to get the calendar date.

Matching rule: value is written ONLY for rows where this station's own
predicted HYDL column is non-null (i.e. present_in_input rows). Rows where
we have no HYDL prediction are left NaN/empty in all 3 new columns too --
per instruction, never fabricate a reference value for a row we didn't
predict.

Duplicate EOST files per station (some stations have 2 files under
different DOMES/receiver codes, e.g. AMUR_18705M001... and
AMUR_19388M001...): the file with the most date-overlap against this
station's own HYDL dates is used.

Idempotent: safe to re-run -- always recomputed from the original 6-column
CSV, never accumulates duplicate columns (any pre-existing *_HYDL_up_mm
columns are dropped and rebuilt first).
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEP_DIR = Path(r"G:\ESMGFZ\NGL_Cleaned_Data_SignalSeparated")
MJD_EPOCH = pd.Timestamp("1858-11-17")

SOURCES = [
    ("ERA5_HYDL_up_mm", Path(r"G:\ESMGFZ\EOST\ERA5"), "era5"),
    ("GLDAS2_HYDL_up_mm", Path(r"G:\ESMGFZ\EOST\GLDAS2"), "gldas2"),
    ("MERRA2_HYDL_up_mm", Path(r"G:\ESMGFZ\EOST\Merra2"), "merra2"),
]

ORIGINAL_COLS = ["date", "present_in_input", "NTAL", "NTOL", "HYDL", "Noise"]


def load_eost_up(path):
    """Whitespace-separated MJD N E U file -> pd.Series(date -> Up, mm), deduped."""
    arr = pd.read_csv(path, sep=r"\s+", header=None, names=["mjd", "N", "E", "U"])
    dates = (MJD_EPOCH + pd.to_timedelta(np.floor(arr["mjd"].values), unit="D")).normalize()
    s = pd.Series(arr["U"].values, index=dates)
    return s[~s.index.duplicated(keep="last")]


def best_series_for_station(sta, want_dates_index, dir_, ext):
    candidates = sorted(dir_.glob(f"{sta}_*_NEU_daily.{ext}"))
    if not candidates:
        return None, None
    if len(candidates) == 1:
        return load_eost_up(candidates[0]), candidates[0].name
    best_s, best_name, best_overlap = None, None, -1
    for c in candidates:
        s = load_eost_up(c)
        overlap = int(s.index.isin(want_dates_index).sum())
        if overlap > best_overlap:
            best_overlap, best_s, best_name = overlap, s, c.name
    return best_s, best_name


def main():
    files = sorted(SEP_DIR.glob("*_source_separation.csv"))
    print(f"[stations] {len(files)} source-separation CSVs in {SEP_DIR}")

    log_lines = []
    n_ok = 0
    for f in files:
        sta = f.name[: -len("_source_separation.csv")]
        try:
            df = pd.read_csv(f, parse_dates=["date"])
            # idempotency: drop any previously-added reference columns before rebuilding
            df = df[[c for c in df.columns if c in ORIGINAL_COLS]]

            hydl_mask = df["HYDL"].notna()
            want_dates = pd.DatetimeIndex(df.loc[hydl_mask, "date"])

            per_source_matched = {}
            for col_name, dir_, ext in SOURCES:
                s, used_file = best_series_for_station(sta, want_dates, dir_, ext)
                if s is None:
                    df[col_name] = np.nan
                    per_source_matched[col_name] = "NO FILE"
                    continue
                vals = s.reindex(df["date"])
                vals.index = df.index
                df[col_name] = np.where(hydl_mask, vals.values, np.nan)
                matched = int(hydl_mask.sum() - pd.isna(df.loc[hydl_mask, col_name]).sum())
                per_source_matched[col_name] = f"{matched}/{int(hydl_mask.sum())} ({used_file})"

            df.to_csv(f, index=False)
            n_ok += 1
            log_lines.append(f"{sta}: OK -- " + "; ".join(f"{k}={v}" for k, v in per_source_matched.items()))
        except Exception as e:
            log_lines.append(f"{sta}: ERROR -- {type(e).__name__}: {e}")

    (SEP_DIR / "add_eost_hydl_reference_columns_log.txt").write_text(
        "\n".join(log_lines) + "\n", encoding="utf-8")
    print(f"\nDone. {n_ok}/{len(files)} CSVs updated with ERA5/GLDAS2/MERRA2 HYDL-Up reference columns.")
    print(f"Log: {SEP_DIR / 'add_eost_hydl_reference_columns_log.txt'}")


if __name__ == "__main__":
    main()

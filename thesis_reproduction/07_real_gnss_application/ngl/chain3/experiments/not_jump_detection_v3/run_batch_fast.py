r"""
Fast, CSV-only batch driver for Version 3, built for large runs (~10k
stations). Standalone experiment, same status as run_batch.py -- reads
raw NGL tenv3 data, writes only under the output directory given on the
command line. Never touches offset_pipeline or the raw tenv3 corpus.

Differences from run_batch.py (see its docstring for what's unchanged):

  1. Writes exactly ONE CSV per station -- the corrected series
     (mjd/date/t_years/original_mm/background_mm/jump_component_mm/
     residual_mm/corrected_mm) -- and nothing else per station: no
     iteration table, no candidate-diagnostics table, no JSON summary,
     no PNG plots. This skips `run_not_station_v3.run()`'s own file
     writes and figure entirely and calls the iterative pipeline
     directly, so none of that I/O or matplotlib work happens at all
     (matplotlib is not even imported by this module).
  2. Uses the same underlying algorithm as Version 3 (`iterate.py`,
     `model.py`, `candidate_ops.py`, and the NOT engine in
     experiments/not_jump_detection/not_algorithm.py) -- UNCHANGED
     scientifically. Those modules were separately sped up (vectorized
     NOT search + redundant-refit caching in iterate.py, see their own
     docstrings/comments) with before/after equivalence verified by
     experiments/not_jump_detection/test_not_algorithm.py and
     experiments/not_jump_detection_v3/test_v3.py (27/27 passing,
     including explicit fast-vs-reference equivalence tests) --
     confirmed to produce IDENTICAL confirmed jumps/RMSE/corrected
     series on the EDE_/up worked example (4 confirmed jumps,
     RMSE=5.26mm) before and after. This script only removes per-station
     I/O and unrelated redundant computation; it does not change what
     gets detected or corrected.
  3. One additional batch-level manifest CSV (station, status, n_obs,
     n_confirmed, converged, elapsed_seconds, error) -- also just a CSV.
  4. Accepts an explicit --raw-dir so it can be pointed at ANY tenv3
     corpus, not just the one baked into offset_pipeline.config
     (RAW_TENV3_DIR = G:\GNSS\NGL_Data\tenv3). This matters: pointing
     --station-source at a different corpus directory WITHOUT also
     setting --raw-dir would silently read station codes from that
     directory but the actual observation VALUES from the unrelated
     fixed corpus instead (that is what run_batch.py's
     load_actual_observation_sequence does internally -- it always
     reads from RAW_TENV3_DIR, regardless of where the station list
     came from). When --raw-dir is given, this script reads the tenv3
     files directly from THAT directory instead (same column layout/
     parsing as offset_pipeline.io.tenv3_reader.read_tenv3_raw, just
     parametrized by directory -- see `read_tenv3_from_dir` below).

Usage:
    C:\Python313\python.exe experiments\not_jump_detection_v3\run_batch_fast.py ^
        --station-source "G:\GNSS\NGL_Data\GNSS_Completeness_Over_90" ^
        --out-dir "G:\GNSS_Pipeline_v2\experiments\Selected_Stations_Fast" ^
        --component up --workers 4

    C:\Python313\python.exe experiments\not_jump_detection_v3\run_batch_fast.py ^
        --station-source "G:\NGL_09\Common_with_EOST" ^
        --raw-dir "G:\NGL_09\Common_with_EOST" ^
        --out-dir "G:\GNSS_Pipeline_v2\experiments\Common_with_EOST_Fast" ^
        --component up --workers 4
"""
from __future__ import annotations

import os

# See run_batch.py for why this must happen before numpy/scipy/
# statsmodels are imported anywhere: pins each worker PROCESS to
# single-threaded BLAS so --workers controls all the parallelism.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd

from offset_pipeline.config import (
    MJD_EPOCH, RAW_TENV3_DIR, TENV3_COLUMNS, TENV3_N_FIELDS, COMPONENT_COLUMNS,
)
from offset_pipeline.core import to_decimal_year

from experiments.not_jump_detection.run_not_station import load_actual_observation_sequence
from experiments.not_jump_detection_v3.config import V3Config
from experiments.not_jump_detection_v3.iterate import run_iterative_pipeline
from experiments.not_jump_detection_v3.run_not_station_v3 import apply_corrections
from experiments.not_jump_detection_v3.run_batch import discover_station_codes

from datetime import date as _date, timedelta as _timedelta

_MJD_EPOCH_DATE = _date.fromisoformat(MJD_EPOCH)


def read_tenv3_from_dir(raw_dir: Path, station: str, component: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Same parsing/reconstruction as offset_pipeline.io.tenv3_reader
    .read_tenv3_raw + core.preprocess.load_component_series +
    experiments.not_jump_detection.run_not_station
    .load_actual_observation_sequence combined into one function --
    just parametrized by directory instead of hardcoded to
    offset_pipeline's RAW_TENV3_DIR, so a DIFFERENT tenv3 corpus (e.g.
    G:\\NGL_09\\Common_with_EOST) is actually read, not silently
    substituted with data from the fixed corpus. Returns
    (mjd, date, y_mm) exactly like load_actual_observation_sequence:
    actual-observations-only, sorted, de-duplicated by mjd, y_mm
    relative to the first observation in mm.
    """
    ref_col, frac_col, sig_col = COMPONENT_COLUMNS[component]
    path = Path(raw_dir) / f"{station.upper()}.tenv3"
    if not path.exists():
        raise FileNotFoundError(f"No tenv3 file for station '{station}': {path}")

    rows = []
    with open(path) as f:
        header_seen = False
        for line in f:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "site" and not header_seen:
                header_seen = True
                continue
            if len(parts) != TENV3_N_FIELDS:
                continue
            rows.append(parts)
    if not rows:
        raise ValueError(f"Station '{station}': 0 parseable data rows in {path}")

    raw = pd.DataFrame(rows, columns=TENV3_COLUMNS)
    numeric_cols = [c for c in TENV3_COLUMNS if c not in ("site", "yymmmdd")]
    for c in numeric_cols:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")

    ref_full_col = {"e0": "e0", "n0": "n0", "u0": "u0"}[ref_col]
    value_m = (raw[ref_full_col] + raw[frac_col]).to_numpy(dtype=float)
    sigma_m = raw[sig_col].to_numpy(dtype=float)
    mjd = raw["mjd"].round().to_numpy(dtype="int64")

    is_finite = np.isfinite(value_m) & np.isfinite(sigma_m)
    mjd, value_m = mjd[is_finite], value_m[is_finite]
    date = np.array([np.datetime64(_MJD_EPOCH_DATE + _timedelta(days=int(m))) for m in mjd])

    order = np.argsort(mjd, kind="mergesort")
    mjd, date, value_m = mjd[order], date[order], value_m[order]

    _, first_idx = np.unique(mjd, return_index=True)
    first_idx = np.sort(first_idx)
    mjd, date, value_m = mjd[first_idx], date[first_idx], value_m[first_idx]

    y_mm = (value_m - value_m[0]) * 1000.0
    return mjd, date, y_mm


def process_one_station_fast(station: str, component: str, out_root: str, cfg_kwargs: dict,
                              raw_dir: str | None = None) -> dict:
    """Runs in a worker process -- must be picklable (module-level
    function, plain-data arguments only). Writes exactly one CSV
    (the corrected series) for this station/component and returns a
    small manifest row -- no other file is written."""
    t0 = time.time()
    out_root = Path(out_root)
    try:
        if raw_dir is not None:
            mjd, date, y_mm = read_tenv3_from_dir(Path(raw_dir), station, component)
        else:
            mjd, date, y_mm = load_actual_observation_sequence(station, component)
        t_years = to_decimal_year(date)
        cfg = V3Config(**cfg_kwargs)

        result = run_iterative_pipeline(t_years, date, y_mm, cfg)
        accepted = [m for m in result.final_metrics if m.accepted]
        final = result.final_model

        corrected = apply_corrections(y_mm, [m.candidate_index for m in accepted],
                                       {m.candidate_index: m.final_jump_mm for m in accepted})

        series_df = pd.DataFrame({
            "mjd": mjd,
            "date": [str(np.asarray(d).astype("datetime64[D]")) for d in date],
            "t_years": t_years,
            "original_mm": y_mm,
            "background_mm": final.background_mm,
            "jump_component_mm": final.jump_component_mm,
            "residual_mm": final.residual_mm,
            "corrected_mm": corrected,
        })
        out_path = out_root / f"{station}_{component}_v3_corrected.csv"
        series_df.to_csv(out_path, index=False)

        return {
            "station": station, "component": component, "status": "ok",
            "n_observations": len(y_mm), "n_confirmed": len(accepted),
            "n_candidates_total": len(result.final_metrics),
            "converged": result.converged, "n_iterations_used": result.n_iterations_used,
            "final_rmse_mm": final.rmse_mm, "final_mad_mm": final.mad_mm,
            "csv_path": str(out_path),
            "elapsed_seconds": round(time.time() - t0, 1),
        }
    except Exception as e:
        return {
            "station": station, "component": component, "status": "error",
            "error": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc(),
            "elapsed_seconds": round(time.time() - t0, 1),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--station-source", default=r"G:\GNSS\NGL_Data\GNSS_Completeness_Over_90")
    parser.add_argument("--raw-dir", default=None,
                         help="Directory to actually read tenv3 observation data from. Defaults to "
                              "offset_pipeline's fixed RAW_TENV3_DIR (G:\\GNSS\\NGL_Data\\tenv3). Set this "
                              "explicitly whenever --station-source points at a DIFFERENT corpus (e.g. "
                              r"G:\NGL_09\Common_with_EOST) so the actual files there are read, not the fixed corpus.")
    parser.add_argument("--out-dir", default=r"G:\GNSS_Pipeline_v2\experiments\Selected_Stations_Fast")
    parser.add_argument("--component", default="up", choices=["east", "north", "up"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="process only the first N stations (testing)")
    args = parser.parse_args()

    source = Path(args.station_source)
    raw_dir = Path(args.raw_dir) if args.raw_dir else None
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    stations = discover_station_codes(source, raw_dir=raw_dir)
    if args.limit:
        stations = stations[:args.limit]
    print(f"{len(stations)} stations to process, component={args.component}, workers={args.workers}")
    print(f"Reading raw data from: {raw_dir if raw_dir else RAW_TENV3_DIR}")
    print(f"Results -> {out_root}  (one CSV per station, no plots/JSON)")

    cfg_kwargs = {}  # V3Config() defaults
    t_start = time.time()
    results = []
    n_done = 0

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(process_one_station_fast, st, args.component, str(out_root), cfg_kwargs,
                        str(raw_dir) if raw_dir else None): st
            for st in stations
        }
        for fut in as_completed(futures):
            st = futures[fut]
            try:
                res = fut.result()
            except Exception as e:  # should not happen -- process_one_station_fast already catches internally
                res = {"station": st, "component": args.component, "status": "error", "error": str(e)}
            results.append(res)
            n_done += 1
            elapsed = time.time() - t_start
            eta = elapsed / n_done * (len(stations) - n_done)
            print(f"[{n_done}/{len(stations)}] {st}: {res['status']} "
                  f"({res.get('elapsed_seconds', '?')}s) -- elapsed {elapsed / 60:.1f} min, "
                  f"ETA {eta / 60:.1f} min")

    total_elapsed = time.time() - t_start
    ok = [r for r in results if r["status"] == "ok"]
    failed = [r for r in results if r["status"] != "ok"]

    print(f"\n=== Batch complete: {len(ok)}/{len(stations)} succeeded, {len(failed)} failed, "
          f"{total_elapsed / 60:.1f} minutes total ===")
    if failed:
        print("Failed stations:")
        for r in failed:
            print(f"  {r['station']}: {r.get('error')}")

    manifest_path = out_root / "batch_manifest.csv"
    pd.DataFrame(results).drop(columns=["traceback"], errors="ignore").to_csv(manifest_path, index=False)
    print(f"Wrote batch manifest: {manifest_path}")


if __name__ == "__main__":
    main()

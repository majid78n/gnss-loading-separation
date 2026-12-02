r"""
Batch driver for Version 3: run experiments/not_jump_detection_v3 on a
list of stations, in parallel, and produce a before/after comparison
plot for each station.

Standalone experiment (same status as V1/V2/V3 individually) -- reads
raw NGL tenv3 data, writes only under the output directories given on
the command line. Never touches offset_pipeline or the raw tenv3 corpus.

Usage (defaults match the current request):

    C:\Python313\python.exe experiments\not_jump_detection_v3\run_batch.py ^
        --station-source "G:\GNSS\NGL_Data\GNSS_Selected_200" ^
        --out-dir "G:\GNSS_Pipeline_v2\experiments\Selected_Stations" ^
        --plot-dir "G:\GNSS_Pipeline_v2\experiments\Selected_Stations\Plot_Comparison" ^
        --component up --workers 6

`--station-source` may be a directory of `<STATION>.csv`/`.tenv3` files
(only the filename stem is used -- any file whose stem matches an
actual `G:\GNSS\NGL_Data\tenv3\<STATION>.tenv3` is treated as a
selected station; anything else, e.g. a metadata CSV that isn't a
station code, is silently skipped) or a plain text file with one
station code per line.
"""
from __future__ import annotations

import os

# MUST be set before numpy/scipy/statsmodels are imported anywhere (by
# this module or any module it imports below) -- without this, each
# worker process's BLAS calls try to use multiple internal threads, and
# with several worker PROCESSES doing that simultaneously they
# massively oversubscribe the machine's cores and each station gets
# SLOWER, not faster, than running one at a time. Pinning every
# thread-pool env var to 1 makes each worker single-threaded internally,
# so the parallelism comes entirely from the process pool below, which
# is what --workers is actually meant to control.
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

import matplotlib
matplotlib.use("Agg")  # headless -- required for worker processes
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from offset_pipeline.config import RAW_TENV3_DIR

from experiments.not_jump_detection_v3.config import V3Config
from experiments.not_jump_detection_v3.run_not_station_v3 import run as run_v3_station


def discover_station_codes(source: Path, raw_dir: Path | None = None) -> list[str]:
    """Station codes from a directory of per-station files, or a plain
    text list file (one code per line). Only codes with an actual
    matching raw tenv3 file are kept -- this is what automatically
    excludes non-station metadata files (e.g. a "selected_..._stations.csv"
    summary sitting alongside the per-station files) without needing to
    hardcode their names. `raw_dir` is the directory checked for that
    matching tenv3 file -- defaults to the fixed offset_pipeline corpus
    (RAW_TENV3_DIR) for backward compatibility, but pass the SAME
    directory as `source` (or wherever the actual data lives) when
    `source` is itself a different corpus, so this doesn't silently
    validate station codes against the wrong directory."""
    if source.is_dir():
        stems = sorted({p.stem.upper() for p in source.iterdir() if p.is_file()})
    else:
        stems = sorted({line.strip().upper() for line in source.read_text().splitlines() if line.strip()})

    raw_dir = raw_dir if raw_dir is not None else RAW_TENV3_DIR
    codes = [s for s in stems if (raw_dir / f"{s}.tenv3").exists()]
    skipped = sorted(set(stems) - set(codes))
    if skipped:
        print(f"Skipped {len(skipped)} entries with no matching tenv3 file "
              f"(e.g. non-station metadata files): {skipped[:5]}{' ...' if len(skipped) > 5 else ''}")
    return codes


def make_before_after_plot(station: str, component: str, date, y_mm, corrected_mm,
                            confirmed_epochs: list[str], out_path: Path) -> None:
    """One lightweight before/after figure per station -- deliberately
    simpler than the full Version-3 5-panel diagnostic (which is already
    saved per-station under the main output directory); this is meant
    for fast visual scanning across many stations in one folder."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, sharey=True)

    ax = axes[0]
    ax.plot(date, y_mm, ".", color="tab:blue", markersize=2.5)
    for e in confirmed_epochs:
        ax.axvline(np.datetime64(e), color="tab:red", linewidth=1.3, alpha=0.85)
    ax.set_ylabel("mm")
    ax.set_title(f"{station} -- {component}: BEFORE (original NGL series); "
                 f"red lines = {len(confirmed_epochs)} confirmed jump(s)")
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(date, corrected_mm, ".", color="tab:green", markersize=2.5)
    ax.set_ylabel("mm")
    ax.set_xlabel("date (actual NGL observation epochs only, no gap-filling)")
    ax.set_title("AFTER (confirmed step offsets removed; trend/annual/semiannual preserved)")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def process_one_station(station: str, component: str, out_root: str, plot_root: str,
                         cfg_kwargs: dict) -> dict:
    """Runs in a worker process -- must be picklable (module-level
    function, plain-data arguments only)."""
    t0 = time.time()
    out_root = Path(out_root)
    plot_root = Path(plot_root)
    try:
        cfg = V3Config(**cfg_kwargs)
        station_out_dir = out_root / station
        # return_arrays=True: the before/after plot below reuses these
        # directly -- the iterative pipeline runs exactly ONCE per
        # station, not twice.
        result_summary = run_v3_station(station, component, cfg, out_dir=station_out_dir,
                                         make_plot=True, verbose=False, return_arrays=True)

        date = result_summary.pop("_date")
        y_mm = result_summary.pop("_y_mm")
        corrected = result_summary.pop("_corrected_mm")
        plot_path = plot_root / f"{station}_{component}_before_after.png"
        make_before_after_plot(station, component, date, y_mm, corrected,
                                result_summary["confirmed_epochs"], plot_path)

        result_summary["status"] = "ok"
        result_summary["elapsed_seconds"] = round(time.time() - t0, 1)
        return result_summary
    except Exception as e:
        return {
            "station": station, "component": component, "status": "error",
            "error": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc(),
            "elapsed_seconds": round(time.time() - t0, 1),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--station-source", default=r"G:\GNSS\NGL_Data\GNSS_Selected_200")
    parser.add_argument("--out-dir", default=r"G:\GNSS_Pipeline_v2\experiments\Selected_Stations")
    parser.add_argument("--plot-dir", default=r"G:\GNSS_Pipeline_v2\experiments\Selected_Stations\Plot_Comparison")
    parser.add_argument("--component", default="up", choices=["east", "north", "up"])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=None, help="process only the first N stations (testing)")
    args = parser.parse_args()

    source = Path(args.station_source)
    out_root = Path(args.out_dir)
    plot_root = Path(args.plot_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    plot_root.mkdir(parents=True, exist_ok=True)

    stations = discover_station_codes(source)
    if args.limit:
        stations = stations[:args.limit]
    print(f"{len(stations)} stations to process, component={args.component}, workers={args.workers}")
    print(f"Results -> {out_root}")
    print(f"Before/after plots -> {plot_root}")

    cfg_kwargs = {}  # V3Config() defaults; override here if a batch-wide setting is needed
    t_start = time.time()
    results = []
    n_done = 0

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(process_one_station, st, args.component, str(out_root), str(plot_root), cfg_kwargs): st
            for st in stations
        }
        for fut in as_completed(futures):
            st = futures[fut]
            try:
                res = fut.result()
            except Exception as e:  # should not happen -- process_one_station already catches internally
                res = {"station": st, "component": args.component, "status": "error", "error": str(e)}
            results.append(res)
            n_done += 1
            elapsed = time.time() - t_start
            eta = elapsed / n_done * (len(stations) - n_done)
            status = res["status"]
            print(f"[{n_done}/{len(stations)}] {st}: {status} "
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

    manifest_df = pd.DataFrame(results)
    manifest_path = out_root / "batch_manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)
    print(f"Wrote batch manifest: {manifest_path}")

    (out_root / "batch_run_info.json").write_text(json.dumps({
        "station_source": str(source), "component": args.component, "workers": args.workers,
        "n_stations": len(stations), "n_ok": len(ok), "n_failed": len(failed),
        "total_elapsed_minutes": round(total_elapsed / 60, 2),
    }, indent=2))


if __name__ == "__main__":
    main()

r"""
Standalone test: run NOT (Baranowski, Chen & Fryzlewicz, 2019) jump
detection on one real NGL station/component.

This is explicitly NOT part of the offset_pipeline (paper: Arias-
Gallegos et al. 2026) pipeline -- it is a separate experiment, "what
happens if we point a different, published change-point method at this
station's data." It reuses offset_pipeline only to LOAD the raw NGL
observations (no duplication of parsing logic); it does not call, use,
or write any offset_pipeline Phase 1/2 output.

Usage:
    C:\Python313\python.exe experiments\not_jump_detection\run_not_station.py STATION COMPONENT [--M 2000]

Default (this run): STATION=J131, COMPONENT=up.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import matplotlib.pyplot as plt
import numpy as np

from offset_pipeline.core import load_component_series
from experiments.not_jump_detection.not_algorithm import detect_jumps_not

OUT_DIR = Path(__file__).resolve().parent / "outputs"


def load_actual_observation_sequence(station: str, component: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load the ORIGINAL NGL observations for one station/component
    (reusing offset_pipeline's raw reader -- Phase 1 code, not modified,
    not re-implemented) and return them as an ORDERED SEQUENCE OF ACTUAL
    OBSERVATIONS ONLY:

        mjd    : the real MJD of each observation (for reporting/plots)
        date   : matching calendar date
        y_mm   : value in mm, relative to the first observation (same
                 convention as offset_pipeline's Phase 1, for readability
                 only -- NOT does not care about absolute scale)

    No gap-filling: unlike Phase 1's RegularDailySeries, this is exactly
    the paper's Y_1, ..., Y_T regularly-indexed-by-OBSERVATION-COUNT
    series -- see the flagged note in not_algorithm.py's module
    docstring about what this does and does not represent about elapsed
    calendar time.
    """
    series = load_component_series(station, component)
    finite = series.is_finite
    mjd = series.mjd[finite]
    date = series.date[finite]
    value_m = series.value_m[finite]

    order = np.argsort(mjd, kind="mergesort")
    mjd = mjd[order]
    date = date[order]
    value_m = value_m[order]

    # de-duplicate exact-duplicate mjd (defensive; corpus has none per
    # Phase 0 inspection, but this script must not silently double-count
    # an observation for the paper's regularly-indexed-by-count model)
    _, first_idx = np.unique(mjd, return_index=True)
    first_idx = np.sort(first_idx)
    mjd, date, value_m = mjd[first_idx], date[first_idx], value_m[first_idx]

    y_mm = (value_m - value_m[0]) * 1000.0
    return mjd, date, y_mm


def plot_result(station: str, component: str, date: np.ndarray, y_mm: np.ndarray,
                 result, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cps = result.change_points

    # piecewise-constant fitted mean, for visual reference (segment means)
    bounds = [0] + sorted(cps) + [len(y_mm)]
    fitted = np.empty_like(y_mm)
    for a, b in zip(bounds[:-1], bounds[1:]):
        fitted[a:b] = y_mm[a:b].mean()

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    ax = axes[0]
    ax.plot(date, y_mm, ".", color="tab:blue", markersize=3, label="original NGL series (actual observations only, mm)")
    ax.plot(date, fitted, "-", color="tab:red", linewidth=1.5, label="NOT piecewise-constant mean fit")
    for cp in cps:
        ax.axvline(date[cp], color="tab:red", linestyle="--", linewidth=1, alpha=0.7)
    ax.set_ylabel("mm (relative to first observation)")
    ax.set_title(
        f"{station} -- {component}: NOT jump detection (Baranowski, Chen & Fryzlewicz 2019, scenario 1)\n"
        f"q\u0302={len(cps)} change points, M={result.M_intervals} intervals, "
        f"sigma0_hat={result.sigma0_hat * 1000:.3f} mm, sSIC={result.ssic_selected:.1f}"
    )
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    residual = y_mm - fitted
    ax.plot(date, residual, ".", color="tab:purple", markersize=3, label="residual: y - NOT piecewise-constant fit")
    ax.axhline(0, color="0.6", linewidth=0.8)
    for cp in cps:
        ax.axvline(date[cp], color="tab:red", linestyle="--", linewidth=1, alpha=0.7)
    ax.set_ylabel("residual (mm)")
    ax.set_xlabel("date (actual NGL observation epochs only, no gap-filling)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run(station: str, component: str, M: int, seed: int) -> None:
    print(f"=== NOT jump detection (standalone experiment): {station} / {component} ===")
    mjd, date, y_mm = load_actual_observation_sequence(station, component)
    T = len(y_mm)
    print(f"Loaded {T} actual observations ({date[0].astype('datetime64[D]')} .. "
          f"{date[-1].astype('datetime64[D]')}), gaps NOT filled (paper's model assumes a regular index).")

    result = detect_jumps_not(y_mm, M=M, alpha=1.0, q_max=25, seed=seed, standardize=True)

    print(f"\nsigma0_hat (MAD) = {result.sigma0_hat:.6f} mm")
    print(f"Selected threshold zeta = {result.zeta_selected}")
    print(f"Selected sSIC = {result.ssic_selected:.4f}")
    print(f"Number of change points detected: {len(result.change_points)}")
    print(f"Solution path length (distinct models evaluated): {len(result.solution_path)}")

    rows = []
    for cp in sorted(result.change_points):
        d = date[cp].astype("datetime64[D]")
        jump_mm = float(np.mean(y_mm[cp:cp + 5]) - np.mean(y_mm[max(0, cp - 5):cp])) if 0 < cp < T else float("nan")
        print(f"  change point at observation index {cp}, date {d}, "
              f"local jump estimate (5-pt means) ~= {jump_mm:.2f} mm")
        rows.append({"obs_index": int(cp), "mjd": int(mjd[cp]), "date": str(d), "local_jump_mm": jump_mm})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result_path = OUT_DIR / f"{station}_{component}_not_result.json"
    result_path.write_text(json.dumps({
        "station": station,
        "component": component,
        "method": "NOT (Baranowski, Chen & Fryzlewicz 2019), scenario 1, sSIC alpha=1",
        "note": "Standalone experiment, not part of offset_pipeline / the paper-based Phase 1-2 work.",
        "n_observations": T,
        "M_intervals": M,
        "seed": seed,
        "sigma0_hat_mm": result.sigma0_hat,
        "zeta_selected": result.zeta_selected,
        "ssic_selected": result.ssic_selected,
        "n_change_points": len(result.change_points),
        "change_points": rows,
        "solution_path_length": len(result.solution_path),
        "caveat_index_not_calendar_time": (
            "change point 'obs_index' is a position in the sequence of "
            "actual observations only; gap days are not represented, so "
            "index spacing does not equal calendar-day spacing near data gaps."
        ),
    }, indent=2))
    print(f"\nWrote result JSON: {result_path}")

    plot_path = OUT_DIR / f"{station}_{component}_not_diagnostic.png"
    plot_result(station, component, date, y_mm, result, plot_path)
    print(f"Wrote plot: {plot_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("station", nargs="?", default="J131")
    parser.add_argument("component", nargs="?", default="up", choices=["east", "north", "up"])
    parser.add_argument("--M", type=int, default=2000, help="number of random intervals (paper recommends 10000; default 2000 for speed)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.station.upper(), args.component, args.M, args.seed)


if __name__ == "__main__":
    main()

r"""
Version 3: iterative joint background + step regression, run on one
station. Standalone experiment, same status as Version 1/2 -- does not
touch offset_pipeline or Version 1/2's own code/outputs.

Usage:
    C:\Python313\python.exe experiments\not_jump_detection_v3\run_not_station_v3.py STATION COMPONENT
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

from offset_pipeline.core import to_decimal_year
from offset_pipeline.io import date_to_mjd
from experiments.not_jump_detection.run_not_station import load_actual_observation_sequence

from experiments.not_jump_detection_v3.candidate_ops import metrics_to_dataframe
from experiments.not_jump_detection_v3.config import V3Config
from experiments.not_jump_detection_v3.iterate import iterations_to_dataframe, run_iterative_pipeline
from experiments.not_jump_detection_v3.model import background_design

OUT_DIR = Path(__file__).resolve().parent / "outputs"


def apply_corrections(y_mm: np.ndarray, confirmed_idx: list[int], jumps_mm: dict) -> np.ndarray:
    n = len(y_mm)
    corrected = y_mm.copy()
    for idx in confirmed_idx:
        step = (np.arange(n) >= idx).astype(float)
        corrected = corrected - jumps_mm[idx] * step
    return corrected


def make_figure(station, component, date, t_years, y_mm, result, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final = result.final_model
    accepted = [m for m in result.final_metrics if m.accepted]
    rejected = [m for m in result.final_metrics if not m.accepted]
    n_iter_shown = len(result.residual_history)

    n_cand_lines = len(result.final_metrics) + 2
    panel4_ratio = max(2.6, 0.16 * n_cand_lines)
    fig = plt.figure(figsize=(13, 8 + 2.2 * n_iter_shown + 2.4 * panel4_ratio))
    total_rows = 1 + n_iter_shown + 1 + 1 + 1  # panel1, panelN(iterations), panel3, panel4, panel5
    gs = gridspec.GridSpec(total_rows, 1, height_ratios=[2] + [1.1] * n_iter_shown + [2, panel4_ratio, 3.2], hspace=0.7)

    # --- Panel 1: original series + full model + confirmed/rejected ---
    ax = fig.add_subplot(gs[0])
    ax.plot(date, y_mm, ".", color="tab:blue", markersize=3, label="original NGL series (mm)")
    ax.plot(date, final.fitted_mm, "-", color="tab:red", linewidth=1.2, label="full model (background + confirmed steps)")
    ax.plot(date, final.background_mm, "--", color="tab:orange", linewidth=1.0, label="trend + annual + semiannual background only")
    for m in rejected:
        ax.axvline(np.datetime64(m.candidate_epoch), color="0.6", linestyle=":", linewidth=1, alpha=0.7)
    for m in accepted:
        ax.axvline(np.datetime64(m.candidate_epoch), color="tab:red", linestyle="-", linewidth=1.5, alpha=0.9)
    ax.set_ylabel("mm")
    ax.set_title(f"{station} -- {component}: Version 3 (iterative joint background + step regression)\n"
                 f"Panel 1: original + full model; grey dotted=rejected candidate, red solid=confirmed jump")
    ax.legend(loc="best", fontsize=7.5)
    ax.grid(True, alpha=0.3)

    # --- Panel 2 (spans n_iter_shown rows): residual at each iteration ---
    for i, r in enumerate(result.residual_history):
        axi = fig.add_subplot(gs[1 + i])
        axi.plot(date, r, ".", color="tab:purple", markersize=2.5)
        axi.axhline(0, color="0.6", linewidth=0.8)
        rec = result.iterations[i]
        axi.set_ylabel(f"it {i}\n(mm)", fontsize=8)
        axi.set_title(f"residual at start of iteration {i}: RMSE={rec.rmse_mm:.2f}mm, "
                       f"MAD={rec.mad_mm:.2f}mm, {rec.n_candidates} candidates, {rec.n_confirmed} confirmed",
                       fontsize=8.5, loc="left")
        axi.grid(True, alpha=0.3)
        if i == 0:
            axi.text(0.01, 0.95, "Panel 2: iterative residual (ramps should flatten as iterations proceed)",
                      transform=axi.transAxes, fontsize=9, va="top", weight="bold")

    # --- Panel 3: corrected series ---
    ax = fig.add_subplot(gs[1 + n_iter_shown])
    corrected = apply_corrections(y_mm, [m.candidate_index for m in accepted],
                                   {m.candidate_index: m.final_jump_mm for m in accepted})
    ax.plot(date, y_mm, ".", color="0.75", markersize=2, label="original")
    ax.plot(date, corrected, ".", color="tab:green", markersize=3, label="corrected (confirmed jumps removed only)")
    for m in accepted:
        ax.axvline(np.datetime64(m.candidate_epoch), color="tab:red", linestyle="-", linewidth=1.3, alpha=0.7)
    ax.set_ylabel("mm")
    ax.set_title("Panel 3: final corrected series (trend/annual/semiannual preserved, only confirmed steps removed)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- Panel 4: candidate diagnostics table ---
    ax = fig.add_subplot(gs[2 + n_iter_shown])
    ax.axis("off")
    dbic_col = "\u0394BIC"
    header = (f"{'epoch':<12}{'idx':>6}{'1st_it':>7}{'J(mm)':>8}{'SNR':>7}{'persist':>9}"
              f"{dbic_col:>10}{'n_pre':>6}{'n_post':>7}{'min_dist(d)':>12}  decision")
    lines = [header, "-" * len(header)]
    for m in sorted(result.final_metrics, key=lambda m: m.candidate_index):
        decision = "ACCEPT" if m.accepted else f"REJECT ({m.rejection_reason})"
        pr = "inf" if not np.isfinite(m.persistence_ratio) else f"{m.persistence_ratio:6.2f}"
        md = "inf" if not np.isfinite(m.min_distance_to_other_jump_days) else f"{m.min_distance_to_other_jump_days:9.0f}"
        lines.append(f"{m.candidate_epoch:<12}{m.candidate_index:>6}{m.first_detected_iteration:>7}"
                      f"{m.final_jump_mm:>8.2f}{m.snr:>7.2f}{pr:>9}{m.delta_BIC:>10.1f}"
                      f"{m.n_before:>6}{m.n_after:>7}{md:>12}  {decision}")
    ax.set_ylim(0, 1)
    ax.text(0.0, 1.0, "Panel 4: final candidate diagnostics (Step 6)\n" + "\n".join(lines),
            family="monospace", fontsize=6.4, va="top", ha="left", transform=ax.transAxes, clip_on=True)

    # --- Panel 5: model components ---
    ax = fig.add_subplot(gs[3 + n_iter_shown])
    Xb = background_design(t_years)
    trend = Xb[:, 0] * final.beta0 + Xb[:, 1] * final.beta1
    annual = Xb[:, 2] * final.A1 + Xb[:, 3] * final.B1
    semiannual = Xb[:, 4] * final.A2 + Xb[:, 5] * final.B2
    offset = y_mm.max() - y_mm.min()
    ax.plot(date, y_mm, ".", markersize=2, color="tab:blue", label="original NGL")
    ax.plot(date, trend + offset * 0.3, "-", color="black", linewidth=1, label="trend component (+offset for display)")
    ax.plot(date, annual + offset * 0.5, "-", color="tab:green", linewidth=0.8, label="annual component (+offset)")
    ax.plot(date, semiannual + offset * 0.65, "-", color="tab:olive", linewidth=0.8, label="semiannual component (+offset)")
    ax.plot(date, final.background_mm + offset * 0.8, "-", color="tab:orange", linewidth=1, label="total background (+offset)")
    ax.plot(date, final.jump_component_mm - offset * 0.15, "-", color="tab:red", linewidth=1.2, label="jump component (-offset)")
    ax.plot(date, final.residual_mm - offset * 0.35, ".", markersize=2, color="tab:purple", label="final residual (-offset)")
    ax.axhline(-offset * 0.15, color="0.7", linewidth=0.5)
    ax.axhline(-offset * 0.35, color="0.7", linewidth=0.5)
    ax.set_ylabel("mm (components vertically offset for visibility)")
    ax.set_xlabel("date (actual NGL observation epochs only, no gap-filling)")
    ax.set_title("Panel 5: model components (trend / annual / semiannual / background / jumps / residual)")
    ax.legend(loc="upper left", fontsize=6.5, ncol=2)
    ax.grid(True, alpha=0.3)

    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def run(station: str, component: str, cfg: V3Config, out_dir: Path | None = None,
        make_plot: bool = True, verbose: bool = True, return_arrays: bool = False) -> dict:
    """Run Version 3 for one station/component, loading the ORIGINAL raw
    NGL series (via load_actual_observation_sequence). Thin wrapper
    around run_from_arrays() -- see that function for what actually
    happens; this one only adds "where do t_years/date/y_mm come from."
    """
    mjd, date, y_mm = load_actual_observation_sequence(station, component)
    t_years = to_decimal_year(date)
    return run_from_arrays(station, component, t_years, date, y_mm, cfg, out_dir=out_dir,
                            make_plot=make_plot, verbose=verbose, return_arrays=return_arrays,
                            mjd=mjd)


def run_from_arrays(station: str, component: str, t_years, date, y_mm, cfg: V3Config,
                     out_dir: Path | None = None, make_plot: bool = True, verbose: bool = True,
                     return_arrays: bool = False, input_label: str = "raw NGL", mjd=None) -> dict:
    """Run the Version 3 algorithm on an ALREADY-LOADED series (t_years,
    date, y_mm as parallel arrays, no NaNs -- caller's responsibility to
    have dropped any missing/flagged epochs beforehand, since this
    function does not gap-fill or NaN-check). This is what run() calls
    after loading the raw series, and what a caller feeding in a
    DIFFERENT input (e.g. an already outlier/trend-cleaned series --
    see Selected_Stations_Cleaned/run_double_clean.py) should call
    directly instead of run().

    `input_label` is used only in the printed banner/log, so it's clear
    from the console output (and nowhere else) which series this
    particular call actually ran on.
    """
    out_dir = Path(out_dir) if out_dir is not None else OUT_DIR
    log = print if verbose else (lambda *a, **k: None)

    log(f"=== Version 3: iterative joint background+step regression: {station} / {component} "
        f"(input: {input_label}) ===")
    n = len(y_mm)
    log(f"{n} observations ({np.asarray(date[0]).astype('datetime64[D]')} .. "
        f"{np.asarray(date[-1]).astype('datetime64[D]')})")

    result = run_iterative_pipeline(t_years, date, y_mm, cfg)

    log(f"\nConverged: {result.converged} after {result.n_iterations_used} iteration(s) "
        f"(max_iterations={cfg.max_iterations})")

    it_df = iterations_to_dataframe(result.iterations)
    if verbose:
        print("\n--- Iteration table ---")
        with pd.option_context("display.width", 200, "display.max_colwidth", 40):
            print(it_df[["iteration", "number_of_candidates", "number_confirmed", "RMSE_mm", "MAD_mm",
                          "BIC", "model_improvement_BIC", "converged"]].to_string(index=False))

    accepted = [m for m in result.final_metrics if m.accepted]
    rejected = [m for m in result.final_metrics if not m.accepted]
    final = result.final_model

    log(f"\n--- Final model (background + {len(accepted)} confirmed steps) ---")
    log(f"beta1 (trend) = {final.beta1:.3f} mm/yr")
    log(f"annual amplitude = {np.hypot(final.A1, final.B1):.2f} mm")
    log(f"semiannual amplitude = {np.hypot(final.A2, final.B2):.2f} mm")
    log(f"final residual: RMSE={final.rmse_mm:.2f} mm, MAD={final.mad_mm:.2f} mm, BIC={final.bic:.1f}")

    log(f"\nTotal distinct candidates ever seen: {len(result.final_metrics)}")
    log(f"Confirmed: {len(accepted)}   Rejected: {len(rejected)}")
    for m in sorted(accepted, key=lambda m: m.candidate_index):
        log(f"  CONFIRMED {m.candidate_epoch}: J={m.final_jump_mm:+.2f} mm "
            f"(SNR={m.snr:.2f}, persistence={m.persistence_ratio:.2f}, dBIC={m.delta_BIC:.1f}, "
            f"first seen iteration {m.first_detected_iteration})")
    for m in sorted(rejected, key=lambda m: m.candidate_index):
        log(f"  rejected  {m.candidate_epoch}: {m.rejection_reason} (first seen iteration {m.first_detected_iteration})")

    post2018 = [m for m in result.final_metrics if m.candidate_epoch >= "2018-01-01"]
    log(f"\n--- Candidates dated 2018 or later ({len(post2018)}) ---")
    for m in sorted(post2018, key=lambda m: m.candidate_index):
        status = "CONFIRMED" if m.accepted else f"REJECTED ({m.rejection_reason})"
        log(f"  {m.candidate_epoch}: SNR={m.snr:.2f}, persistence={m.persistence_ratio:.2f}, "
            f"dBIC={m.delta_BIC:.1f} -> {status}")

    # --- save outputs ---
    out_dir.mkdir(parents=True, exist_ok=True)
    it_path = out_dir / f"{station}_{component}_v3_iterations.csv"
    it_df.to_csv(it_path, index=False)
    log(f"\nWrote iteration table: {it_path}")

    cand_df = metrics_to_dataframe(result.final_metrics)
    cand_path = out_dir / f"{station}_{component}_v3_candidates.csv"
    cand_df.to_csv(cand_path, index=False)
    log(f"Wrote final candidate table: {cand_path}")

    corrected = apply_corrections(y_mm, [m.candidate_index for m in accepted],
                                   {m.candidate_index: m.final_jump_mm for m in accepted})
    if mjd is None:
        # derive from date when the caller didn't already have it (e.g.
        # a non-raw input series such as an outlier/trend-cleaned CSV)
        mjd = [date_to_mjd(pd.Timestamp(d).date()) for d in date]
    series_df = pd.DataFrame({
        "mjd": mjd, "date": [str(np.asarray(d).astype("datetime64[D]")) for d in date],
        "t_years": t_years, "original_mm": y_mm, "background_mm": final.background_mm,
        "jump_component_mm": final.jump_component_mm, "residual_mm": final.residual_mm,
        "corrected_mm": corrected,
    })
    series_path = out_dir / f"{station}_{component}_v3_corrected.csv"
    series_df.to_csv(series_path, index=False)
    log(f"Wrote corrected series: {series_path}")

    summary = {
        "station": station, "component": component, "method": "Version 3: iterative joint background+step regression",
        "n_observations": n, "converged": result.converged, "n_iterations_used": result.n_iterations_used,
        "final_beta1_mm_per_yr": final.beta1,
        "final_annual_amplitude_mm": float(np.hypot(final.A1, final.B1)),
        "final_semiannual_amplitude_mm": float(np.hypot(final.A2, final.B2)),
        "final_rmse_mm": final.rmse_mm, "final_mad_mm": final.mad_mm, "final_bic": final.bic,
        "n_candidates_total": len(result.final_metrics), "n_confirmed": len(accepted), "n_rejected": len(rejected),
        "confirmed_jumps": [{"epoch": m.candidate_epoch, "index": m.candidate_index, "jump_mm": m.final_jump_mm,
                              "snr": m.snr, "persistence_ratio": m.persistence_ratio, "delta_BIC": m.delta_BIC,
                              "first_detected_iteration": m.first_detected_iteration}
                             for m in sorted(accepted, key=lambda m: m.candidate_index)],
        "rejected_candidates": [{"epoch": m.candidate_epoch, "index": m.candidate_index, "reason": m.rejection_reason,
                                  "first_detected_iteration": m.first_detected_iteration}
                                 for m in sorted(rejected, key=lambda m: m.candidate_index)],
    }
    summary_path = out_dir / f"{station}_{component}_v3_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    log(f"Wrote summary JSON: {summary_path}")

    if make_plot:
        fig_path = out_dir / f"{station}_{component}_v3_diagnostic.png"
        make_figure(station, component, date, t_years, y_mm, result, fig_path)
        log(f"Wrote diagnostic figure: {fig_path}")

    print(f"[done] {station}/{component}: {n} obs, {len(accepted)} confirmed jump(s), "
          f"RMSE={final.rmse_mm:.2f}mm, converged={result.converged}")

    summary_out = {
        "station": station, "component": component, "n_observations": n,
        "converged": result.converged, "n_iterations_used": result.n_iterations_used,
        "n_candidates_total": len(result.final_metrics), "n_confirmed": len(accepted), "n_rejected": len(rejected),
        "final_rmse_mm": final.rmse_mm, "final_mad_mm": final.mad_mm,
        "confirmed_epochs": [m.candidate_epoch for m in sorted(accepted, key=lambda m: m.candidate_index)],
        "confirmed_jumps_mm": [round(m.final_jump_mm, 3) for m in sorted(accepted, key=lambda m: m.candidate_index)],
        "out_dir": str(out_dir),
    }
    if return_arrays:
        # for callers (e.g. run_batch.py) that need the raw series again
        # without paying the cost of re-running the iterative pipeline
        summary_out["_date"] = date
        summary_out["_y_mm"] = y_mm
        summary_out["_corrected_mm"] = corrected
    return summary_out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("station", nargs="?", default="EDE_")
    parser.add_argument("component", nargs="?", default="up", choices=["east", "north", "up"])
    args = parser.parse_args()
    run(args.station.upper(), args.component, V3Config())


if __name__ == "__main__":
    main()

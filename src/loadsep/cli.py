"""Command-line interface. Run `loadsep --help` or `loadsep <command> --help`.

Commands (in workflow order; see docs/pipeline.md):
  prepare-grids   sub-daily -> daily and 0.5 deg -> 1 deg loading grids
  make-noise      synthetic white + power-law noise grid
  train           closed-loop training from a YAML config
  evaluate        closed-loop evaluation of all candidate cells
  preprocess      clean and reduce real GNSS vertical series (steps, outliers, trend)
  separate        apply a trained model to real GNSS series
  compare         statistics of the estimates against reference series
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def _cmd_prepare_grids(a):
    from .data.grid_prep import export_daily, regrid_2x2, sorted_files
    daily = export_daily(sorted_files(a.input_glob), a.daily_out, a.steps_per_day, a.variable, a.name)
    if a.regrid_out:
        regrid_2x2(daily, a.regrid_out)


def _cmd_make_noise(a):
    from .noise import NoiseParams, generate_noise_grid
    p = NoiseParams(d=a.d, phi_w=a.phi_w, phi_pl=1 - a.phi_w, sigma_d_mm=a.sigma_d_mm, warmup_days=a.warmup_days)
    generate_noise_grid(a.reference_grid, a.out, p, seed=a.seed, n_days=a.n_days)


def _cmd_train(a):
    from .config import load_config
    from .training import train
    cfg = load_config(a.config)
    if a.epochs is not None:
        cfg.train.epochs = a.epochs
    train(cfg)


def _cmd_evaluate(a):
    from .config import load_config
    from .evaluation.closed_loop import evaluate
    evaluate(load_config(a.config), a.checkpoint)


def _cmd_preprocess(a):
    from .io.gnss import read_csv_series
    from .io.sinex import all_steps
    from .preprocessing import PreprocessConfig, robust_trajectory
    stations = pd.read_csv(a.stations)
    steps = all_steps(a.discontinuities, a.sitelogs) if (a.discontinuities or a.sitelogs) else {}
    extra = pd.read_csv(a.steps_csv, parse_dates=["date"]) if a.steps_csv else None
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    cfg = PreprocessConfig(start=a.start, end=a.end)
    rows, series = [], []
    for sta in stations["station"].astype(str):
        f = Path(a.series_dir) / a.pattern.format(station=sta)
        if not f.exists():
            rows.append(dict(station=sta, status="file not found")); continue
        df = read_csv_series(f, a.date_col, a.value_col, a.scale_to_mm)
        st = list(steps.get(sta.upper(), []))
        if extra is not None:
            st += list(extra.loc[extra.station.astype(str) == sta, "date"])
        ser, info = robust_trajectory(df.date, df.up_mm, sorted(set(st)), cfg)
        rows.append(dict(station=sta, **info))
        if ser is not None:
            series.append(pd.DataFrame({"station": sta, "date": ser.index, "up_mm": ser.values}))
    pd.DataFrame(rows).to_csv(out_dir / "preprocess_inventory.csv", index=False)
    if series:
        pd.concat(series).to_csv(out_dir / "preprocessed_series.csv", index=False)
    print(f"{len(series)} of {len(rows)} stations kept -> {out_dir}")


def _cmd_separate(a):
    from .inference import separate_table
    from .model import load_checkpoint
    from .training.trainer import resolve_device
    device = resolve_device(a.device)
    model = load_checkpoint(a.checkpoint, device=device)
    df = pd.read_csv(a.series)
    out = separate_table(model, df, start=a.start, n_days=a.n_days, batch=a.batch, device=device)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"{out.station.nunique()} stations, {len(out)} rows -> {a.out}")


def _cmd_compare(a):
    from .evaluation.metrics import agreement_class, stats_vs
    est = pd.read_csv(a.estimates, parse_dates=["date"])
    ref = pd.read_csv(a.reference, parse_dates=["date"])
    m = est.merge(ref[["station", "date", "ref_mm"]], on=["station", "date"], how="left")
    rows = []
    for sta, g in m.groupby("station"):
        s = stats_vs(g[f"{a.component}_mm"].to_numpy()[None], g["ref_mm"].to_numpy()[None])
        rows.append(dict(station=sta, **{k: float(v[0]) for k, v in s.items()}))
    t = pd.DataFrame(rows)
    t["class"] = agreement_class(t.r, t.rel_rmse, a.component)
    t.to_csv(a.out, index=False)
    print(t[["r", "rel_rmse", "std_ratio"]].median().to_string())
    print(t["class"].value_counts().to_string())


def main(argv=None):
    p = argparse.ArgumentParser(prog="loadsep", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("prepare-grids", help="daily means and 2x2 regridding of a loading product")
    s.add_argument("--input-glob", required=True, help="e.g. 'ESMGFZ/NTAL/*.nc' (files must sort chronologically)")
    s.add_argument("--steps-per-day", type=int, required=True, help="8 for 3-hourly, 1 for daily")
    s.add_argument("--variable", default="duV", help="vertical displacement variable (ESMGFZ: duV)")
    s.add_argument("--name", default="source")
    s.add_argument("--daily-out", required=True)
    s.add_argument("--regrid-out", help="also write the 2x2 conservative regrid here")
    s.set_defaults(func=_cmd_prepare_grids)

    s = sub.add_parser("make-noise", help="synthetic white + power-law noise grid (Hector model)")
    s.add_argument("--reference-grid", required=True, help="noise is generated where this grid is finite on day 0")
    s.add_argument("--out", required=True)
    s.add_argument("--d", type=float, default=0.48)
    s.add_argument("--phi-w", type=float, default=0.292)
    s.add_argument("--sigma-d-mm", type=float, default=4.32)
    s.add_argument("--warmup-days", type=int, default=1000)
    s.add_argument("--n-days", type=int, default=None)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=_cmd_make_noise)

    s = sub.add_parser("train", help="closed-loop training")
    s.add_argument("--config", required=True)
    s.add_argument("--epochs", type=int, help="override train.epochs (e.g. 1 for a smoke test)")
    s.set_defaults(func=_cmd_train)

    s = sub.add_parser("evaluate", help="closed-loop evaluation")
    s.add_argument("--config", required=True)
    s.add_argument("--checkpoint")
    s.set_defaults(func=_cmd_evaluate)

    s = sub.add_parser("preprocess", help="preprocess real GNSS vertical series")
    s.add_argument("--stations", required=True, help="CSV with a 'station' column")
    s.add_argument("--series-dir", required=True)
    s.add_argument("--pattern", default="{station}.csv")
    s.add_argument("--date-col", default="date"); s.add_argument("--value-col", default="up_mm")
    s.add_argument("--scale-to-mm", type=float, default=1.0)
    s.add_argument("--discontinuities", help="SINEX with +SOLUTION/DISCONTINUITY (e.g. soln_IGc20.snx)")
    s.add_argument("--sitelogs", help="site-log SINEX (e.g. sitelogs.snx)")
    s.add_argument("--steps-csv", help="CSV with station,date of additional known steps")
    s.add_argument("--start", default="2000-01-01"); s.add_argument("--end", default="2022-12-31")
    s.add_argument("--out-dir", required=True)
    s.set_defaults(func=_cmd_preprocess)

    s = sub.add_parser("separate", help="apply a trained model to real series")
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--series", required=True, help="CSV with station,date,up_mm (e.g. preprocessed_series.csv)")
    s.add_argument("--out", required=True)
    s.add_argument("--start", default="2000-01-01"); s.add_argument("--n-days", type=int, default=8401)
    s.add_argument("--batch", type=int, default=32); s.add_argument("--device", default="auto")
    s.set_defaults(func=_cmd_separate)

    s = sub.add_parser("compare", help="statistics of one component against a reference")
    s.add_argument("--estimates", required=True, help="output of `loadsep separate`")
    s.add_argument("--reference", required=True, help="CSV with station,date,ref_mm")
    s.add_argument("--component", required=True, choices=["NTAL", "NTOL", "HYDL"])
    s.add_argument("--out", required=True)
    s.set_defaults(func=_cmd_compare)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()

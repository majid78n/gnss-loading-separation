# Pipeline: commands, inputs, outputs

Every step is a `loadsep` sub-command. Each sub-command is a thin wrapper around a documented Python function, so the same steps can be scripted. `loadsep <command> --help` lists every option.

```mermaid
flowchart LR
  pg[prepare-grids] --> mn[make-noise] --> tr[train] --> ev[evaluate]
  pp[preprocess] --> sp[separate] --> cp[compare]
  tr -. checkpoint .-> sp
```

| # | Command | Function | Input | Output | Thesis |
|---|---|---|---|---|---|
| 1 | `prepare-grids` | `data.grid_prep.export_daily`, `regrid_2x2` | sub-daily or daily ESMGFZ NetCDF files (`duV`) | daily 0.5° file; 1° file (`up`, m) | Sect. 2.1 |
| 2 | `make-noise` | `noise.generate_noise_grid` | a 1° reference grid (defines the cells and the days) | noise grid (`up`, m; `generated` flag) | Sect. 2.2 |
| 3 | `train` | `training.train` | YAML config, four 1° grids | `runs/<name>/`: see below | Sect. 2.3, Ch. 3 |
| 4 | `evaluate` | `evaluation.closed_loop.evaluate` | YAML config, checkpoint | `tables/per_cell_metrics.csv`, `pooled_*.csv` | Ch. 3 |
| 5 | `preprocess` | `preprocessing.robust_trajectory` | station list, per-station series, optional SINEX/step files | `preprocess_inventory.csv`, `preprocessed_series.csv` | Sect. 1.4.2 |
| 6 | `separate` | `inference.separate_table` | checkpoint, `station,date,up_mm` table | `station,date,NTAL_mm,NTOL_mm,HYDL_mm,Noise_mm` | Sect. 2.4, Ch. 4 |
| 7 | `compare` | `evaluation.metrics.stats_vs`, `agreement_class` | estimates, `station,date,ref_mm` reference | per-station n, r, rmse, rel_rmse, std_ratio, class | Ch. 4 |

## 1 · `prepare-grids`

```bash
loadsep prepare-grids --input-glob "ESMGFZ/NTAL/*.nc" --steps-per-day 8 --name NTAL \
    --daily-out data/NTAL_05deg_daily.nc --regrid-out data/grids/NTAL_1deg.nc
```

- **Daily mean:** each run of `steps-per-day` consecutive fields is averaged. The files must sort chronologically and start at 00:00.
- **Regridding:** each 1° cell is the area-weighted (cos φ) mean of its 2 × 2 children. If any child is NaN (ocean), the 1° cell is NaN, as in the thesis code.

## 2 · `make-noise`

```bash
loadsep make-noise --reference-grid data/grids/HYDL_1deg.nc --out data/grids/Noise_1deg.nc --seed 0
```

- **Model:** n = σ_d [√φ_w w + √φ_pl (h ∗ v)], with the defaults of the thesis noise cube (d 0.48, φ_w 0.292, σ_d 4.32 mm, warm-up 1000 days).
- **Random numbers:** each cell k draws from `default_rng([seed, k])`, so a cell's noise does not depend on how many cells are generated.
- **Equations and caveats:** see [method.md](method.md#3-synthetic-noise).

## 3 · `train`

```bash
loadsep train --config configs/closed_loop_thesis.yaml              # thesis setup
loadsep train --config configs/closed_loop_small_test.yaml --epochs 1   # smoke test
```

`runs/<name>/` receives the following outputs. Their columns match those of the thesis run, so they can be compared with `results/final_run/`.

| File | Content |
|---|---|
| `config.yaml` | the resolved configuration |
| `<out_dir>/cache/candidates_targets.npy`, `candidates_meta.json` | the candidate series (m), shared by all runs in `out_dir` and re-used by `evaluate`. Delete the cache after changing the grids. |
| `tables/cell_split.csv` | lat, lon and split of every candidate |
| `best_<name>.pt` | weights at the lowest validation loss |
| `losses.csv` | per-epoch losses (train/val, total, corr, recon, per-source MSE·λ·w and correlation) |
| `run_summary.json` | split sizes, best epoch, λ_c, parameters |

## 4 · `evaluate`

```bash
loadsep evaluate --config configs/closed_loop_thesis.yaml --checkpoint models/patchformer_thesis.pt
```

**What it computes.** The model is run on every candidate cell. For each cell it writes:
- r, RMSE, relative RMSE, amplitude ratio and variance share per source;
- each metric in mm and in normalised units.

It also writes pooled statistics per split (`pooled_normalized.csv`, `pooled_mm.csv`).

**Checking against the thesis.** With the thesis grids and checkpoint, `per_cell_metrics.csv` must match `results/final_run/tables/per_cell_metrics.csv` to within GPU floating-point differences. `notebooks/verify_equivalence_colab.ipynb` checks this.

## 5–7 · real GNSS

See [quickstart.md](quickstart.md).

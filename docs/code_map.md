# Code map

This page lists every module of `src/loadsep/`, what it does, and where its code comes from in `thesis_reproduction/`.

In the Status column:
- *Port* means that the formulas are unchanged and only paths and interfaces were changed;
- *New* means that the code was written for the package and was not used for the thesis results.

Each module's docstring repeats this information.

## Dependency map

```mermaid
flowchart TD
  constants --> io
  config --> training
  io --> data
  data --> training
  model --> training
  training --> evaluation
  model --> inference
  io --> preprocessing
  preprocessing --> cli
  inference --> cli
  evaluation --> cli
  training --> cli
  noise --> cli
```

## Module table

| Module | Main objects | Purpose | Status | Thesis origin |
|---|---|---|---|---|
| `constants` | `SOURCES`, `THESIS_START`, `THESIS_N_DAYS`, `daily_axis`, `grid_1deg` | shared constants | Port | training notebook, sect. 1–2 |
| `config` | `ExperimentConfig`, `load_config`, `save_config` | YAML ↔ dataclasses | New | values from notebook sect. 2 / thesis Table B.1 |
| `io.grids` | `open_up`, `candidate_mask`, `read_cells`, `check_same_grid` | read the daily grids; candidate cells | Port (the fixed-grid assert was generalised) | notebook sect. 4 |
| `io.gnss` | `read_csv_series`, `read_tenv3`, `read_igs_plh` | read GNSS series | `read_igs_plh` is a port; the others are new | `07_real_gnss_application/igs/run_igs_real_gnss.py` (`preprocess`) |
| `io.sinex` | `discontinuity_steps`, `sitelog_steps`, `all_steps` | steps from SINEX | Port | `run_igs_real_gnss.py` (`igs_steps`, `sitelog_steps`, `all_steps`) |
| `io.eost` | `load_eost_up`, `best_eost` | EOST reference files | Port | `07_real_gnss_application/ngl/compare_ntal_ntol_eost_134.py` |
| `data.grid_prep` | `export_daily`, `regrid_2x2` | daily means; 0.5° → 1° | Port | `01_data_preparation/export_global_daily.py`, `regrid_to_1deg.py` |
| `data.dataset` | `normalize`, `split_cells`, `load_candidates` | closed-loop samples and split | Port | notebook sect. 4 |
| `noise.hector` | `NoiseParams`, `simulate`, `expected_sample_variance` | white + power-law noise | **New** (re-implementation) | `02_noise_generation/noise_direct_1deg_analysis.py` (`simulate`, validation) |
| `noise.grid` | `generate_noise_grid` | noise NetCDF in the cube format | **New** | – (the Hector 2.1 generator was not recovered) |
| `model.patchformer` | `PatchFormer`, `load_checkpoint` | network | Port (layer names identical, strict load) | notebook sect. 5; `04_model/run_real_gnss_separation_2models.py` |
| `training.loss` | `SeparationLoss`, `variance_weights`, `pearson` | loss | Port | notebook sect. 6 |
| `training.trainer` | `train`, `prepare`, `evaluate_loss` | training loop | Port (the `deterministic` flag is new) | notebook sect. 7 |
| `evaluation.closed_loop` | `evaluate`, `Pooled` | per-cell and pooled closed-loop metrics | Port (the spectral and position diagnostics are not ported) | notebook sect. 8 |
| `evaluation.metrics` | `stats_vs`, `agreement_class` | real-data statistics | Port (`std_ratio` added) | `run_real_gnss_separation_2models.py`; `09_figures_and_tables/real_gnss/plot_tier_examples_3x3_final_v3.py` |
| `preprocessing.trajectory` | `robust_trajectory`, `hampel_flags`, `design_matrix` | IGS-style preprocessing | Port | `run_igs_real_gnss.py` (`preprocess`, `hampel_flags`) |
| `inference.separate` | `place_on_calendar`, `separate`, `separate_table` | real-data separation | Port | `04_model/run_real_gnss_separation_2models.py` (`separate_grid`) |
| `cli` | `main` | `loadsep` command | New | – |

"Notebook" means `thesis_reproduction/05_training/gnss_1d_patchformer_closed_loop_final.ipynb`.

## What is *not* in the package

These parts of the thesis remain in `thesis_reproduction/` only:
- **NGL preprocessing:** the offset handling and the NOT jump detection, `07_real_gnss_application/ngl/chain3`. The package ships the IGS preprocessing chain only.
- **GRACE loading computation:** `08_external_validation/grace`.
- **Figure scripts:** `09_figures_and_tables`.
- **Closed-loop diagnostics:** the spectral, calendar and compensation diagnostics, `06_synthetic_evaluation`.
- **Supplementary experiments:** `supplementary_experiments`.

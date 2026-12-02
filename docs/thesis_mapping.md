# Thesis figures and tables → code

This page maps each figure and table of the thesis to the script in `thesis_reproduction/` that produced it.
- **Scope:** it covers the archive scripts only. The package (`src/loadsep/`) reproduces the computations behind them (see [code_map.md](code_map.md)), but not the plotting.
- **Paths:** `01/`, `06/`, `09/` … are short for the `thesis_reproduction/` sub-folders `01_data_preparation/`, `06_synthetic_evaluation/`, `09_figures_and_tables/` and so on.
- **Source:** the full data-flow diagram, including the steps whose script was not recovered, is in `thesis_reproduction/documentation/workflow_map.md`. The table below is copied from its section 3.

## Thesis figures → script

| Thesis figure | Generating script (packaged) | Verification |
|---|---|---|
| 1.1 | unresolved (candidate `supplementary_experiments/unresolved_figure_generators/make_fig01_split.py`) | no byte match |
| 1.2 | unresolved (copy of a paper figure; candidate `make_fig01_split.py`) | no byte match |
| 2.1 | `09/thesis_revision/f1_thesis_figures.py`: label edit of the framework PNG (base drawing: candidates `make_fig02_framework.py`, `edit_fig02_framework.py`) | f1 output byte-identical |
| 3.1 | `09/closed_loop/make_ntol_dark_figs.py` → `plot_compensation_fig_v4_split.py` | byte-identical |
| 3.2 | `make_ntol_dark_figs.py` → `plot_fig5_gain_coherence_v2.py` | byte-identical |
| 3.3 | `f1_thesis_figures.py` (re-tiles `plot_maps_print_size.py` output) | byte-identical |
| 4.1 | `f1_thesis_figures.py` (runs `i2_figures.py`) | byte-identical |
| 4.2 | `09/real_gnss/plot_igs_fig7.py` | byte-identical |
| 4.3 | `09/real_gnss/p2_realgnss_figures.py` | byte-identical |
| 4.4 | `f1_thesis_figures.py` (from `r2_real_data.py` output) | byte-identical |
| 4.5 | `f1_thesis_figures.py` (runs `g3_figures.py`) | byte-identical |
| A.1 | unresolved (candidates `make_fig_noise_maps.py`, `make_fig_noise_parameters.py`) | no byte match |
| C.1 | `09/real_gnss/g3_figures.py` | byte-identical |
| D.1 | `f1_thesis_figures.py` | byte-identical |
| D.2 | `f1_thesis_figures.py` (runs `g3_figures.py`) | byte-identical |
| D.3 | `09/real_gnss/n5_figures.py` (R1) | byte-identical |
| D.4 | `p2_realgnss_figures.py` | byte-identical |
| E.1 | `09/closed_loop/plot_figS1_example_series_largefont.py` | byte-identical |
| E.2 | `plot_compensation_fig_v4_split.py` (figS2_reconstruction_percell_v4) | byte-identical |
| E.3, E.4 | `plot_physical_units_figs.py` | byte-identical |
| E.5, E.7 | `make_ntol_dark_figs.py` → `plot_results_rev_figs.py` | byte-identical |
| E.6 | `plot_maps_print_size.py` | byte-identical |

## 4. Thesis tables → script

| Table | Script | Output |
|---|---|---|
| 1.1, 1.2 | descriptive; counts from `compare_offset_sources.py`, `download_ngl_completeness.py`, `build_patchformer_dataset.py`, `run_igs_real_gnss.py` | |
| 3.1 | notebook (normalised) + `recompute_physical_units.py` (mm) | tableA/tableJ_pooled_test |
| 3.2 | `recompute_physical_units.py` | tableJ_bands_mm |
| 3.3 | `r1b_closed_loop_tables.py` | r1b_*.csv |
| 3.4 | `closed_loop_calendar_diagnostics.py` → `r1b_closed_loop_tables.py` | tableH → r1b |
| 4.1, 4.2, 4.4 | `r2_real_data.py` (from `i1`, `n2`, `g2`) | r2_*.csv |
| 4.3 | `n4_masking_experiment.py` | masking_experiment_summary.csv |
| A.1 | `noise_fraction.py` | statistics_global_and_land.csv |
| B.1 | notebook `CFG` | |
| C.x | `g1`, `g1b`, `g2`, `g4`, `g5` | numbers_quoted.json |
| D.1, D.2 | `n2_analysis.py` | numbers.json |
| E.1 | notebook tables | tableA–F |

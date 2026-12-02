# Workflow map

Legend:
- `[x]` = script packaged;
- `[MISSING]` = output exists on disk, but no generating script was recovered;
- `(data)` = file or directory on the author's drive, not included.

## 1. Synthetic closed loop

```
ESMGFZ NTAL/NTOL (3-hourly) + HYDL (daily), 0.5°  (data)
  └─[x] 01/export_global_daily.py ──> DAILY_VERTICAL_05deg/<SRC>_05deg.nc  (renamed later)
       └─[x] 01/regrid_to_1deg.py ──> DAILY_VERTICAL_1deg/{NTAL,NTOL,HYDL}_1deg.nc

NGL residuals (gnss − NTAL − NTOL − HYDL at the stations)
  [MISSING] bicubic interpolation of the 0.5° loadings to the stations
  [x] 02/residual_inputs/add_residual_to_loadings.py | add_loading_residual.py
  [MISSING] writer of Focus_Meeting/Stations_residuals/<STA>.csv
    ├─[x] 02/noise_fraction.py         ─> REML parameters (κ −0.96, white fraction 0.292)
    ├─[x] 02/residual_amplitude_map.py ─> 6.3 mm land-average std
    └─[x] 02/residual_kappa_map.py
         └─ [MISSING] Hector 2.1 generator ─> Noise_1deg_Hector_direct(.nc, _rechunked.nc)
                                               └─[x] 02/noise_direct_1deg_analysis.py (validation only)

{NTAL,NTOL,HYDL}_1deg.nc + Noise_1deg_Hector_direct_rechunked.nc
  └─[x] 05/gnss_1d_patchformer_closed_loop_final.ipynb  (Colab)
        candidates 21,535 → 8,000 train / 2,000 val / 11,535 test (seed 0)
        ─> best_patchformer_land_4src_direct_noise_8k2k.pt (epoch 214), losses.csv,
           run_summary.json, tables/{cell_split, per_cell_metrics, tableA–F}
             ├─[x] 06/recompute_physical_units.py ─> tableJ ─┬─ Table 3.1 (mm), 3.2
             │                                               ├─[x] 09/closed_loop/plot_fig5_gain_coherence_v2.py ─┐
             │                                               └─[x] 09/closed_loop/plot_physical_units_figs.py ─> Figs. E.3, E.4
             ├─[x] 06/verify_compensation.py ─> tableM ─[x] 09/closed_loop/plot_compensation_fig_v4_split.py ─> Fig. E.2 ─┤
             ├─[x] 06/plot_geo_binned_rmse.py ─> tableN ─[x] 09/closed_loop/plot_results_rev_figs.py ─┤
             │                                     [x] 09/closed_loop/make_ntol_dark_figs.py <────────┘ ─> Figs. 3.1, 3.2, E.5, E.7
             ├─[x] 06/closed_loop_calendar_diagnostics.py ─> tableH ─[x] 06/r1b_closed_loop_tables.py ─> Tables 3.3, 3.4
             ├─[x] 09/closed_loop/plot_figS1_example_series_largefont.py ─> Fig. E.1
             └─[x] 09/closed_loop/plot_maps_print_size.py ─> Fig. E.6; map tiles ─[x] 09/thesis_revision/f1 ─> Fig. 3.3
```

Shared modules:
- `04_model/run_real_gnss_separation_2models.py` (PatchFormer, ARCH, `separate_grid`) is imported by every local inference script.
- `06/plot_hist_pred_true.py` (`read_test_cells`, `RUN`, `CKPT`) is imported by the closed-loop scripts.

## 2. Real GNSS

```
NGL .tenv3 (geodesy.unr.edu)
  [x] 07/ngl/chain3/download_ngl_completeness.py ─> G:/NGL_09 (12,335 stations, completeness > 0.9)
  [x] 07/ngl/chain3/fix_reported_offsets.py   (recovered from a transcript) ─> NGL_09/ReportedOffsetFixed
  [MISSING] selection of the 5,044 EOST-matched stations ─> NGL_09/Common_with_EOST
  [x] 07/ngl/chain3/experiments/not_jump_detection_v3/run_batch_fast.py (+ experiments/, offset_pipeline/)
        ─> Common_with_EOST_Fast   [MISSING copy step to G:/ESMGFZ]
  [x] 07/ngl/chain3/clean_and_detrend_eost_fast.py ─> ESMGFZ/NGL_Cleaned_Data (detrend_up_mm)
  [MISSING] interpolation + residual files (see §1)
  [x] 07/ngl/build_patchformer_dataset.py ─> Focus_Meeting/patchformer_dataset.npz (5,044 × 8,401)

IGS combined .plh + soln_IGc20.snx + sitelogs.snx   ([MISSING] download script)
  [x] 07/igs/run_igs_real_gnss.py   (preprocessing Sect. 1.4.2, inference, EOST stats)
        ─> series_igs_2000_2022.npz, pred_igs.npy, refs_*.npz, igs_stats.csv  (629 stations)

EOST (loading.u-strasbg.fr)
  [x] 08/eost/download_era5_hydro_daily.py ─> station match list
  [x] 08/eost/download_merra2_hyd_daily.py | download_gldas2_daily.py | download_ntal_common_stations.py | download_ntol_common_stations.py
  [x] 08/eost/add_eost_hydl_reference_columns.py ─> NGL_Cleaned_Data_SignalSeparated (MERRA2/ERA5/GLDAS2 HYDL columns)

IGS products
  [x] 08/igs625/i1_stats_igs625.py ─> station_stats_igs625.csv ─┬─[x] 09/real_gnss/i2_figures.py ─(f1)─> Figs. 4.1, D.1
                                                                ├─[x] 09/real_gnss/p2_realgnss_figures.py ─> Figs. 4.3, D.4
                                                                └─[x] 08/thesis_revision/r2_real_data.py ─> Tables 4.1, 4.2, 4.4; ─(f1)─> Fig. 4.4
  [x] 09/real_gnss/plot_igs_fig7.py (+ plot_tier_examples_3x3_final_v3.py) ─> Fig. 4.2

NGL products
  [x] 07/ngl/run_real_gnss_final_merra2.py | run_real_gnss_final_ntal_ntol.py (reference caches)
  [x] 07/ngl5044_report/n1 ─> n2 (Tables D.1, D.2) ─> [x] 09/real_gnss/n5_figures.py ─> Fig. D.3
                          n3 (coverage)  n4 (masking, Table 4.3)

GRACE (CSR RL06.3 and JPL mascons, Farrell A5)
  [x] 08/grace/g1_grace_loading_igs.py ─> g1b (near field) ─> g2_compare_igs.py ─┬─[x] 09/real_gnss/g3_figures.py ─> Fig. C.1; ─(f1)─> Figs. 4.5, D.2
                                                                                  └─ g4 numbers, r2 (Table 4.4)
  [x] 08/grace/g5_check_vs_msc_production.py  vs  GRACE_HYDL_FINAL_PIPELINE.py
```

## 3. Thesis figures → script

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

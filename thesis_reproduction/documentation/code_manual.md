# Code manual

For every script in this package, this manual gives:
- **what** it does;
- **how** it does it (method and main steps);
- its **inputs** and **outputs**;
- **how to run** it.

It is written from the code itself: module docstrings, function definitions and the main code paths. Classification and evidence for each file are in `code_inventory.csv`, the dependency graph is in `workflow_map.md`, and the open issues are in `provenance_and_limitations.md`.

All paths are those on the author's machine; the data are not included (see `10_environment/environment_notes.md`). Unless stated otherwise, a script is run as `python <script>.py` from its own folder, with no arguments.

---

## 0. Conventions used throughout

| Item | Definition in the code |
|---|---|
| Time axis | Daily, 2000-01-01 … 2022-12-31: **8,401 days**. Index 0 = 1 Jan 2000. |
| Grid | ESMGFZ 0.5° native grid (360 × 720) → 1° (180 × 360); cell centres at 89.5 … −89.5, −179.5 … 179.5. |
| Sources / output channels | Always in the order **NTAL, NTOL, HYDL, Noise** (channel 0–3). |
| Units | Metres in the NetCDF grids and in training; **millimetres** in all GNSS, EOST and real-data scripts. |
| Mixed synthetic observation | x(t) = NTAL + NTOL + HYDL + synthetic noise, per 1° land cell. |
| Per-cell normalisation (training) | x̃ = (x − mean(x)) / (std(x) + 1e-6). The references are centred and divided by the same std. |
| Real-data normalisation (`separate_grid`) | Mean and std computed over **observed days only**. The series is centred and scaled, gap days are set to 0 (= the station mean), the outputs are multiplied by the std, and the outputs are set to NaN on gap days. |
| Comparison statistics (`stats_vs` and copies) | Over common days (≥ 30), with both series centred: Pearson r; RMSE (mm); relative RMSE = RMSE / std(reference); std (amplitude) ratio = std(estimate) / std(reference). |
| Agreement classes ("tiers") | HYDL, NTAL: good r > 0.7 and rel. RMSE < 0.7; moderate r > 0.5 and rel. RMSE < 1.0; otherwise poor. NTOL: thresholds 0.6/0.8 and 0.4/1.0. |
| Primary references (EOST, CF frame) | HYDL: MERRA-2 (MERRA2_hyd_daily). NTAL: ERA5 + inverted barometer (ERA5_IB). NTOL: ECCO2. Second models: GLDAS2 and ERA5 hydro (HYDL), ERA5_TUGO and ATMIB (NTAL), GLORYS (NTOL). |
| EOST file format | Whitespace-separated, no header: MJD, North, East, Up (mm). MJD is floored to the calendar day. If several files exist per station (different DOMES numbers), the one with the largest date overlap is used. |

---

## 1. `01_data_preparation` — loading grids

### `export_global_daily.py`
- **What:** converts the ESMGFZ loading products into one global daily NetCDF per source on the native 0.5° grid.
- **How:**
  - NTAL and NTOL are 3-hourly: each day's 8 values are averaged (reshape to `(days, 8, lat, lon)`, mean over axis 1).
  - HYDL is already daily and is copied.
  - The vertical component `duV` is written as `up(time, lat, lon)` in metres, with time in "days since 2000-01-01".
  - Writing is streamed year by year to keep memory low; finished sources are skipped.
  - The script also exports two superseded noise/residual products (from `.npz`); the final run does not use them.
- **Inputs:** `G:/ESMGFZ/{NTAL,NTOL,HYDL}/*.nc` (yearly ESMGFZ files).
- **Outputs:** `G:/ESMGFZ/DAILY_VERTICAL/<SRC>.nc`, later renamed to `DAILY_VERTICAL_05deg/<SRC>_05deg.nc`.

### `regrid_to_1deg.py`
- **What:** regrids the 0.5° daily grids to 1°.
- **How:** conservative 2 × 2 block mean. Each 1° cell is the area-weighted mean of the four 0.5° cells it covers, with weights cos(latitude). Processing is in time chunks, compressed (zlib 4), with chunks (64, 180, 360). Finished files are skipped.
- **Inputs:** `G:/ESMGFZ/DAILY_VERTICAL/<SRC>.nc`.
- **Outputs:** `G:/ESMGFZ/DAILY_VERTICAL_1deg/<SRC>.nc`, later renamed `<SRC>_1deg.nc`. These are the training inputs (`up(time=8401, 180, 360)`, m).

---

## 2. `02_noise_generation` — statistics of the real GNSS residuals, and validation of the synthetic noise

> The script that **generated** the final noise cube (`Noise_1deg_Hector_direct.nc`, Hector 2.1) was **not found**. The scripts here measure the target properties from the real residuals and validate the cube afterwards.

### `residual_inputs/add_residual_to_loadings.py`
- **What:** adds `residual_mm = detrend_up_mm − (NTAL + NTOL + HYDL)` to each station's interpolated-loading file (thesis Eq. 2.4).
- **How:** left join on the loading file's calendar (2000–2022). The GNSS value is taken from `NGL_Cleaned_Data/<STA>.csv`. Days without a cleaned GNSS value get NaN; nothing is filled.
- **Inputs:** `G:\ESMGFZ\DAILY_VERTICAL_05deg\Interpolated_Loadings_to_Common_Stations\<STA>_loadings_bicubic.csv` (column `total_mm`); `G:\ESMGFZ\NGL_Cleaned_Data\<STA>.csv`.
- **Outputs:** the `residual_mm` column, appended **in place** to the loading files, plus `residual_summary.csv`.

### `residual_inputs/add_loading_residual.py`
- **What:** the same residual, appended to the GNSS files instead (columns `total_loading_mm`, `residual_mm`).
- **How:** left join on the GNSS calendar. GNSS dates outside 2000–2022 get NaN.
- **Inputs and outputs:** as above; it writes in place to `NGL_Cleaned_Data/<STA>.csv` plus `loading_residual_summary.csv`.

### `noise_fraction.py`
- **What:** estimates, for every station, how the residual noise splits into white and power-law parts (thesis App. A, Table A.1, Fig. A.1 data).
- **How:**
  - Model: residual = A·b + w + p.
    - A·b is the deterministic part (mean, trend, annual, semi-annual), removed by generalised least squares.
    - w is white noise with variance σ_WN².
    - p is power-law noise with PSD ∝ f^κ. It is generated by fractional integration of a white driving noise (variance s_d²) with impulse response h₀ = 1, h_k = h_{k−1}(k − 1 − κ/2)/k.
  - The covariance of each gap-free segment (≥ 60 days) is σ_WN²·I + s_d²·G_N (Toeplitz).
  - The parameters are fitted per station by restricted maximum likelihood (**REML**), with Hessian-based uncertainties.
  - Derived quantities: power-law variance, the white fraction over the station's own record and over an 8,401-day record, and the model and observed PSDs.
  - A self-test on simulated series checks the estimator.
  - Station values are averaged onto a 0.5° grid by inverse-distance weighting.
- **Inputs:** `G:\Focus_Meeting\Stations_residuals\<STA>.csv` (column `residuals`, mm). The writer of these files is missing; see `provenance_and_limitations.md`.
- **Outputs:** `G:\Focus_Meeting\noise_fraction\` — `station_noise_parameters.csv`, `statistics_global_and_land.csv`, `noise_parameters_idw100km_0p5deg.nc`, maps, diagnostics, `REPORT.md`.
- **Run:** `python noise_fraction.py [all|<stage>]`.

### `residual_amplitude_map.py`
- **What:** measures the typical size of the real residuals; this gives the 6.3 mm land-average target.
- **How:**
  - Per station: std of the residual over observed days, if there are at least a minimum number of days.
  - 0.5° grid: inverse-distance-weighted mean (weight 1/max(d, 10 km)²) of the stations within 100 km; cells with no station nearby are left empty.
  - Land average: area-weighted (cos latitude) over the covered land cells, using the Natural Earth land mask.
- **Inputs:** `Stations_residuals/*.csv`; `G:\ESMGFZ\DAILY_VERTICAL_05deg\land_mask_05deg.npy`; station coordinates.
- **Outputs:** `G:\Focus_Meeting\residual_amplitude\` — `station_residual_amplitude.csv`, `residual_amplitude_buffer100km.{png,nc}`, `land_average.txt`.

### `residual_kappa_map.py`
- **What:** the spectral index κ of the residuals.
- **How:**
  1. Per station (span ≥ 2 years): remove the mean, annual and semi-annual terms by least squares.
  2. Compute a Lomb–Scargle periodogram on log-spaced frequencies; gaps are allowed.
  3. κ = OLS slope of log PSD against log f, over 0.5–52 cpy; also over 0.5–10 and 10–52 cpy.
  4. Grid as in `residual_amplitude_map.py`.
- **Inputs:** as above.
- **Outputs:** `station_residual_kappa.csv`, `residual_kappa_buffer100km.{png,nc}`, `kappa_land_average.txt`, `kappa_psd_examples.png`.

### `noise_direct_1deg_analysis.py`
- **What:** an independent, read-only validation of the final noise cube. The generation recipe is unknown, so it is treated as a hypothesis and tested against the data.
- **How:** recipe H is x_t = σ_d[√φ_w·w_t + √φ_pl·(h∗v)_t], using the parameters stored in the file attributes. The script runs in stages:
  - `scan`: structure and QC checks, per-cell moments.
  - `theory`: analytic expectations and the warm-up length T₀.
  - `mc`: a full-size Monte Carlo of recipe H.
  - `spatial`: spatial independence (pair correlations, Moran's I, leading principal component).
  - `whittle`: per-cell Whittle fits.
  - REML context: comparison with the station fits.
  - Report.
- **Inputs:** `G:\ESMGFZ\DAILY_VERTICAL_1deg\Noise_1deg_Hector_direct.nc`; the outputs of `noise_fraction.py`; the old cube `Noise_1deg_Hector.nc` for context.
- **Outputs:** `G:\Focus_Meeting\noise_direct_1deg_analysis\` — `tables/`, `figures/` (PNG and PDF), `cache/`, `REPORT.md`. This report is the source of the validation numbers in App. A.
- **Run:** `python noise_direct_1deg_analysis.py [all|scan|theory|mc|spatial|whittle|...]`.

---

## 3. `04_model` — network definition and real-data inference

### `run_real_gnss_separation_2models.py`
The historical file name is kept because 20+ scripts import it as `rr`.
- **What it provides:**
  - `PositionalEncoding`: sinusoidal, max_len 4096, with an `offset` attribute used only by diagnostics.
  - `PatchFormer(n_src, patch, d_model, n_heads, n_layers, d_ff, dropout)`:
    1. reflect-pad the input to a multiple of 32 (8,401 → 8,416, i.e. 263 patches);
    2. Conv1d patch embedding (kernel = stride = 32);
    3. positional encoding;
    4. 4 × TransformerEncoderLayer (d 128, 4 heads, FFN 256, dropout 0.1, post-LN, ReLU);
    5. linear un-embedding to 32 × n_src values per patch;
    6. crop back to the input length.
  - `ARCH`: the dictionary of these hyper-parameters.
  - `separate_grid(model, n_src, D)`: real-data inference with the normalisation in §0. `separate()` dispatches to it.
  - `stats_vs(pred, ref)`: the statistics in §0.
  - `load_data()`: reads `patchformer_dataset.npz`.
  - `load_eost_refs()`: reads the HYDL reference columns from `NGL_Cleaned_Data_SignalSeparated`.
  - Plotting helpers for the maps.
- **When run as a script:** it compares three superseded checkpoints. This is obsolete and is not used by the thesis.
- **Load the final model:**
  ```python
  m = PatchFormer(4, **ARCH)
  m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False))
  ```

---

## 4. `05_training` — the final closed-loop experiment (Colab)

### `gnss_1d_patchformer_closed_loop_final.ipynb`
- **What:** builds the synthetic dataset, trains the PatchFormer, evaluates every candidate cell, and writes all closed-loop tables and figures of the final run `patchformer_land_4src_direct_noise_8k2k`.
- **How, by notebook section:**
  1. **Environment:** mounts Google Drive and pip-installs `netCDF4`, `xarray`, `cartopy`.
  2. **Configuration (`CFG`):** data and output paths; patch 32; d_model 128; 4 heads; 4 layers; d_ff 256; dropout 0.1; batch 16; lr 1e-3; 220 epochs; patience 40; seed 0; 10,000 sampled cells (8,000 train / 2,000 val); the `retrain` flag.
  3. **Imports and plotting style:** channel order, colours, the `save_fig` and `save_table` helpers.
  4. **Data:**
     - Candidate cells are those where all four sources are finite, the noise file's `generated` flag is set, and HYDL is not constant over the first year: 21,535 cells.
     - Their series are cached in `cache/candidates_targets.npy`.
     - `normalize()` applies the per-cell normalisation.
     - Split: `default_rng(0).choice` picks 10,000 cells, then `permutation` gives 8,000 train and 2,000 val; all remaining 11,535 cells are test. The split is written to `cell_split.csv`.
  5. **Model:** the PatchFormer (identical to `04_model`).
  6. **Loss** = mean(MSE_c · λ_c · w_c) + mean(w_c · (1 − r_c)) + 0.5 · reconstruction MSE.
     - w = [1, 2, 1, 0.2] for NTAL, NTOL, HYDL, Noise.
     - λ_c = 1 / variance of the normalised training reference (7.67, 80.6, 6.17, 1.46).
     - r_c is the per-series Pearson correlation.
     - The reconstruction term is the squared difference between the sum of the four outputs and the input.
  7. **Training:** Adam with cosine annealing over 220 epochs. After every epoch the training and validation loss terms are logged to `losses.csv`. The best validation checkpoint is saved, with early stopping after 40 epochs without improvement (not triggered). Fig. S1 shows the training curves.
  8. **Evaluation of all candidate cells,** in chunks:
     - per-cell metrics (normalised and in mm, using the per-cell σ);
     - pooled statistics per split;
     - error covariance;
     - cell-summed spectra (test cells);
     - error by position within the 32-day patch;
     - `spectra_test.npz`.
  9. **Tables:**
     - A: pooled, normalised;
     - B: pooled in mm (test);
     - C: per-cell distribution;
     - D: error correlation;
     - E: error by period band (Parseval);
     - `per_cell_metrics`;
     - `run_summary.json`.
  10. **Figures:**
      - R1: pooled performance;
      - R2: spectra;
      - R4: error by period and error correlation;
      - R6: error by patch position;
      - R7: best, median and worst cells;
      - R8 and S4–S6: maps;
      - R9: recovery against variance share;
      - R10 / Table F: positional-encoding shift test (not used in the thesis).
  11. **Output-to-Results map:** a table of what each output supports.
- **Inputs:** Drive `MyDrive/Thesis/Experiment_1D/{NTAL,NTOL,HYDL}_1deg.nc`, `Noise_1deg_Hector_direct_rechunked.nc`.
- **Outputs:** `<out>/patchformer_land_4src_direct_noise_8k2k/`:
  - `best_*.pt`, `losses.csv`, `run_summary.json`, `spectra_test.npz`;
  - `tables/*.csv`;
  - `figures/*.png` and `*.pdf`.
  The checkpoint and four of these files are included in `11_final_run_outputs/`.
- **Run:** open in Colab with a GPU runtime and run all cells. If the checkpoint exists and `retrain=False`, the notebook only evaluates.

---

## 5. `06_synthetic_evaluation` — local closed-loop analyses with the final checkpoint

All scripts below except `r1b` and `results_v12_provenance` re-run the final model on CPU. They read the 1° NetCDF files (from `G:/ESMGFZ/UNET`, identical copies) and `tables/cell_split.csv`, and write into the run folder's `tables/`.

### `plot_hist_pred_true.py` (shared helper)
- **Provides:** `read_test_cells()`, which reads the four sources for a block of test cells and applies the training normalisation; and the constants `RUN` (run folder) and `CKPT` (checkpoint path).
- **As a script:** histograms of predicted against true values (mm), pooled over test cells and days, with a check against `per_cell_metrics.csv`. Not in the thesis.
- **Outputs:** `figures_paper/hist_pred_vs_true_test*.png`, `tables/hist_pred_*.csv`.
- **Run:** `python plot_hist_pred_true.py [plot]`. `plot` redraws from the CSV without inference.

### `recompute_physical_units.py`
- **What:** the closed-loop statistics in millimetres, plus the spectral and patch diagnostics.
- **How:** estimate = output × σ_cell; reference = centred reference in mm. On the 11,535 test cells it computes:
  - pooled statistics in mm and in the normalised domain (checked against Tables A and B);
  - the observation variance and the reference-to-observation variance ratio;
  - the reconstruction residual;
  - error correlations;
  - cell-summed rFFT spectra, giving band shares, band relative RMSE, band RMSE and band gain for the bands 2–7, 7–30, 30–120, 120–400 and > 400 days (Parseval);
  - gain = |S_ŷy| / S_yy and coherence = |S_ŷy|² / (S_ŷŷ S_yy) in 60 log period bins;
  - periodograms;
  - MSE by day within the 32-day patch;
  - the positional-shift test on 1,000 cells (seed 2).
  It also computes pooled statistics for the train and val splits.
- **Outputs:** `tables/tableJ_*.csv` — `pooled_{test,train,val}`, `bands_mm`, `coherence_mm_<C>`, `error_correlation_mm`, `periodograms_mm`, `patch_position_mm`, `positional_shift_mm`, `spectral_thresholds_mm`. These feed thesis Tables 3.1 (mm) and 3.2 and Figs. 3.2, E.3, E.4.
- **Run:** `python recompute_physical_units.py [test] [val] [train]`.

### `verify_compensation.py`
- **What:** a time-domain proof of how the output errors compensate each other in the reconstruction.
- **How:**
  - Per cell: e_j = est_j − s_j (estimates not re-centred), L = e_NTAL + e_NTOL + e_HYDL, and r = Σ e_j.
  - The identity MSE(r) = Σ MSE(e_j) + Σ_{i<j} 2⟨e_i, e_j⟩ is evaluated exactly, by summing products over cells and epochs.
  - The mean-offset part of each term is separated out.
  - corr(L, e_noise) is computed four ways: pooled or per cell, uncentred or centred.
- **Outputs:** `tables/tableM_verified_pooled.csv`, `tableM_verified_cells.csv` (data of Figs. 3.1 and E.2).

### `diagnose_compensation.py`
- **What:** the first, frequency-domain computation of the same compensation terms. Pair terms come from rFFT Gram matrices; it adds per-period-band values and the source-order sensitivity of the greedy error budget (6 orders, target first or last).
- **Outputs:** `tables/tableL_compensation_pairs.csv`, `tableL_compensation_cells.csv`, `tableL_order_sensitivity.csv`. Cross-check only.

### `recompute_attribution.py`
- **What:** source attribution in the style of BSS-Eval (Vincent et al., 2006), per period band.
- **How:**
  - Transfer matrix: per cell and band, est_i = Σ G_ij s_j + a_i by least squares; G is averaged over cells with source-energy weights.
  - Greedy orthogonal error budget: target first, then the other sources in order. ‖est_i − s_i‖² is split into amplitude error, leakage from each source, and an unexplained part.
  - The same split for the reconstruction residual.
- **Outputs:** `tables/tableK_transfer_matrix.csv`, `tableK_error_budget.csv`. Not cited as a thesis table.

### `recompute_spectra_patch.py`
- **What:** the normalised-domain version of the band, coherence and patch-position diagnostics, as a check of the notebook's Table E.
- **Outputs:** `tables/tableI_spectral_thresholds.csv`, `tableI_bands_recomputed.csv`, `tableI_patch_position.csv`, `tableI_coherence_<C>.csv`.

### `closed_loop_calendar_diagnostics.py`
- **What:** diagnostics on the 1,000 test cells of the shift test (seed 2):
  - A: network with the positional encoding unshifted and shifted (reproduces Table F);
  - B: date-only baseline, the mean training reference on each date;
  - C: same-date lookup, the mean of the 5 training cells whose input correlates best;
  - D: C with the library shifted by 365 days;
  - **E: gap experiment.** Each test cell gets the observation mask of a randomly drawn NGL station and is normalised and zero-filled as real data. It is evaluated on the observed epochs and compared with the gap-free estimate.
- **Inputs:** additionally, the NGL masks from `G:\Focus_Meeting\patchformer_dataset.npz`.
- **Outputs:** `tables/tableG_calendar_baselines.csv`, `tableG_lookup_neighbours.csv` (A–D, not used in the thesis), and `tableH_gap_effect.csv` (E, used for Table 3.4).

### `plot_geo_binned_rmse.py`
- **What:** per-cell RMSE (mm) and relative RMSE (%) of the test cells, summarised by the median and the 25th–75th percentiles in 10° longitude and 5° latitude bins. Bins with too few cells are listed but not plotted. No inference.
- **Inputs:** `tables/per_cell_metrics.csv`.
- **Outputs:** `tables/tableN_geo_per_cell.csv`, `tableN_geo_bins.csv` (data of Fig. E.5), `figures_paper/fig_geo_*.{png,pdf}`.

### `r1b_closed_loop_tables.py`
- **What:** the thesis-revision closed-loop numbers, from existing outputs only:
  - per-cell statistics restricted to the 1° cells that contain an NGL-5044 or IGS-625 station (cell = floor(lat) + 0.5, floor(lon) + 0.5) — Table 3.3;
  - error correlations;
  - the gap effect binned by station coverage — Table 3.4.
- **Inputs:** `per_cell_metrics.csv`, `tableD_error_correlation_test.csv`, `tableJ_error_correlation_mm.csv`, `tableH_gap_effect.csv`, `patchformer_dataset.npz`, `station_stats_igs625.csv`.
- **Outputs:** `G:\Thesis\PoliMi_Thesis\revision\analysis\out\r1b_*.csv`, `r1b_numbers.json`.

### `results_v12_provenance.py`
- **What:** recomputes every number cited in the paper's Results v12 from the run tables and writes a claim register (claim, value, source file). No inference.
- **Outputs:** `tables/results_v12_register.csv`, `tableS7_regional_sampled.csv`.

---

## 6. `07_real_gnss_application` — real GNSS series

### 6.1 NGL preprocessing chain (`ngl/chain3`)

#### `download_ngl_completeness.py`
- **What:** downloads NGL daily (24 h) `.tenv3` position series (IGS20 frame) for all stations whose completeness exceeds a threshold.
- **How:**
  - Reads `DataHoldings.txt`.
  - Completeness = NumSol / number of days in [Dtbeg, Dtend].
  - Downloads `gps_timeseries/IGS20/tenv3/IGS20/<STA>.tenv3` with a pause between requests; existing files are skipped.
- **Inputs:** geodesy.unr.edu (HTTP, no credentials).
- **Outputs:** `G:\NGL_09\<STA>.tenv3` (12,335 stations at threshold 0.9).
- **Run:** `python download_ngl_completeness.py --threshold 0.9 --outdir G:\NGL_09 [--limit N] [--dry-run] [--overwrite]`.

#### `fix_reported_offsets.py` (recovered from a transcript)
- **What:** corrects the offsets at equipment changes logged by NGL (`steps.txt`, code 1).
- **How:** for each logged date, in chronological order:
  - pre-level = median of up to 30 observations before the date; post-level = median of up to 30 observations on or after it;
  - offset = post − pre, subtracted from every later epoch;
  - the date is skipped if either side has too few observations.
  East, north and up are corrected; height is recomputed as u0 + up.
- **Inputs:** `G:\NGL_09\*.tenv3`, `G:\GNSS\NGL_Data\_meta\steps.txt`.
- **Outputs:** `G:\NGL_09\ReportedOffsetFixed\`, plus a ledger of applied and skipped breaks.

*(Missing step: selection of the 5,044 EOST-matched stations into `G:\NGL_09\Common_with_EOST`.)*

#### `experiments/not_jump_detection_v3/` — undocumented jump detection (NOT + joint regression)
- **What:** finds and removes undocumented jumps in the up series.
- **How (iterative, `iterate.py`):**
  1. Fit jointly (`model.py`) background + steps: x(t) = β₀ + β₁t + annual + semi-annual + Σ J_k·H(t − τ_k). Steps are observation-index indicators, so the fit is robust to gaps.
  2. Run **Narrowest-Over-Threshold** change-point detection (`../not_jump_detection/not_algorithm.py`; Baranowski, Chen & Fryzlewicz, 2019, scenario 1 = piecewise-constant mean, MAD noise scale, sSIC model selection) on the residual.
  3. Merge new candidates with the existing ones (`merge.py`, date tolerance).
  4. Validate every candidate (`candidate_ops.py`): local level jump / SNR, persistence, local slope change, and leave-one-out ΔBIC.
  5. The accepted candidates become the confirmed steps; repeat until nothing changes or the iteration limit is reached.
  6. Final pass with strict thresholds.
  All thresholds are in `config.py` (`V3Config`).
- **Driver used for the thesis data — `run_batch_fast.py`:** parallel over stations, one CSV per station, no plots.
  - **Run:** from `ngl/chain3`:
    ```
    python experiments\not_jump_detection_v3\run_batch_fast.py --station-source G:\NGL_09\Common_with_EOST --raw-dir G:\NGL_09\Common_with_EOST --out-dir <dir>\Common_with_EOST_Fast --component up --workers 4 [--limit N]
    ```
  - **Inputs:** `.tenv3` files in `--raw-dir`.
  - **Outputs:** `<out-dir>/<STA>_up_v3_corrected.csv` with columns mjd, date, t_years, original_mm, background_mm, jump_component_mm, residual_mm, corrected_mm; plus a run summary CSV.
- **Other files:**
  - `run_batch.py`: slower driver with plots.
  - `run_not_station_v3.py`: one station, with a figure.
  - `ngl_steps.py`: documented-offset correction with a MAD-trimmed step fit; not used by the fast driver.
  - `../not_jump_detection/run_not_station.py`: NOT on one station; provides `load_actual_observation_sequence()`.
  - `test_v3.py`, `../not_jump_detection/test_not_algorithm.py`: unit tests (`python -m unittest ...`).
- **`offset_pipeline/`** (helper package): paths and constants (`config.py`), the `.tenv3` column layout, the tenv3 reader (`io/`), decimal-year conversion and regular-daily-series utilities (`core/`), and plots (`diagnostics/`).
- **Note:** `config.py`, `iterate.py` and `merge.py` were modified after the production run.

*(Missing step: copy of the NOT output to `G:\ESMGFZ\Common_with_EOST_Fast`.)*

#### `clean_and_detrend_eost_fast.py`
- **What:** outlier removal and detrending of the jump-corrected series.
- **How:**
  - **Stage 1 (outliers):**
    - screening fit of intercept + annual + semi-annual by MAD-trimmed least squares (k = 4, ≤ 8 iterations);
    - a point is an outlier only if **both** the global 4 × MAD test and a local Hampel filter (±7 days, k = 4) flag it;
    - outliers are set to NaN, with no deletion or interpolation.
  - **Stage 2 (detrend):** robust fit of intercept + trend + annual + semi-annual on the cleaned series. **Only intercept and trend are removed;** the seasonal signal stays.
- **Inputs:** `G:\ESMGFZ\Common_with_EOST_Fast\<STA>_up_v3_corrected.csv` (`corrected_mm`).
- **Outputs:** `G:\ESMGFZ\NGL_Cleaned_Data\<STA>.csv` (date, t_years, corrected_mm, clean_up_mm, outlier_up, detrend_up_mm), `clean_detrend_summary.csv`.

*(Missing steps: bicubic interpolation of the ESMGFZ loading to the stations, and the writer of `Stations_residuals`.)*

### 6.2 NGL station dataset and application (`ngl/`)

#### `build_patchformer_dataset.py`
- **What:** packs the 5,044 stations into one array file.
- **How:** builds a regular daily axis (8,401 days) and fills these arrays:
  - `data[S, T, 5]`: channels gnss_up, ntal, ntol, hydl, residuals (mm), with NaN where missing;
  - `mask`, `stations`, `lat`, `lon`;
  - a spatial split in 5 × 5° blocks with 134 focus stations, plus per-channel mean and std. **This split is not used by the final model.**
- **Inputs:** `G:\Focus_Meeting\Stations_residuals\<STA>.csv`; `G:\GNSS\NGL_Data\GNSS_Selected_200\station_selection_all_features.csv` (coordinates).
- **Outputs:** `G:\Focus_Meeting\patchformer_dataset.npz`, `patchformer_split.csv`, `patchformer_split_map.png`.

#### `compare_ntal_ntol_eost_134.py` (helper)
- **Provides:** `REFS` and `best_eost()`, the EOST readers (convention in §0).
- **As a script:** compares superseded models at 134 stations (obsolete).

#### `run_real_gnss_final_merra2.py`
- **What:** applies the final model to all 5,044 NGL stations, computes HYDL statistics against MERRA-2 and draws the class map. It also defines the `CKPT` constant imported by other scripts.
- **How:** `rr.separate` and `rr.stats_vs`; tiers as in §0.
- **Outputs:** `G:\Focus_Meeting\PatchFormer_Real_GNSS\final_8k2k\final_8k2k_HYDL_vs_MERRA2_stats.csv`, `hydl_quality_tiers_vs_MERRA2.png`.
- **Run:** `python run_real_gnss_final_merra2.py [plot]`.

#### `run_real_gnss_final_ntal_ntol.py`
- **What:** the same for NTAL (ATMIB, ERA5_TUGO, ERA5_IB) and NTOL (ECCO2, GLORYS; GLORYS ends in 2013), plus HYDL against ERA5, GLDAS2 and MERRA-2. It caches the reference series.
- **Outputs:** `final_8k2k_NTAL_NTOL_stats.csv`, `<C>_quality_tiers_vs_<DS>.png`, `refs_cache_<C>_<DS>.npz`.
- **Run:** `python run_real_gnss_final_ntal_ntol.py [plot]`.

### 6.3 IGS application (`igs/`)

#### `run_igs_real_gnss.py`
- **What:** the main real-data run of the thesis, on IGS combined series.
- **How:**
  1. Read the IGS combined daily positions (`<STA>_igs.plh`, IGc20; up = ellipsoidal height, converted from m to mm). Only stations among the 5,044 whose IGS position agrees within 0.02° are kept.
  2. Steps = the union of the position breaks in `soln_IGc20.snx` (including earthquakes) and the equipment events in `sitelogs.snx` (receiver type, antenna or radome, antenna eccentricity).
  3. Robust fit of mean + trend + annual + semi-annual + steps (4 × MAD, ≤ 8 iterations).
  4. Outlier = global 4 × MAD **and** Hampel (±7 days, 4σ); outliers are removed without interpolation.
  5. Refit; remove mean, trend and steps; keep the seasonal terms.
  6. Selection: completeness > 90 % and span > 3 years, giving 629 stations.
  7. Inference with the final checkpoint (`rr.separate`), and statistics against MERRA-2, ERA5_IB and ECCO2.
- **Inputs:** `G:\ESMGFZ\IGS_combination_crd\{plh\, soln_IGc20.snx, sitelogs.snx}`; `patchformer_dataset.npz`; EOST files; checkpoint.
- **Outputs:** `G:\Focus_Meeting\igs_real_gnss\`:
  - `igs_inventory.csv`;
  - `series_igs_2000_2022.npz` (preprocessed series and mask);
  - `pred_igs.npy` (629 × 4 × 8,401, mm);
  - `refs_{HYDL_MERRA2,NTAL_ERA5_IB,NTOL_ECCO2}.npz`;
  - `igs_stats.csv`.

#### `compare_offset_sources.py`
- **What:** compares the IGS site-log equipment events with the NGL step log and the IGS discontinuity file, and counts how many IGS stations are in NGL and in the 5,044 set (Table 1.2).
- **Outputs:** `offset_sources_comparison.csv`, `igs_stations_*.csv`.

#### `verify_fig7_independent.py`
- **What:** independently recomputes everything shown in Fig. 4.2: normalisation, inference, references read from the original files, statistics, classes and the representative-station rule. It prints the comparison.

### 6.4 NGL-5044 report (`ngl5044_report/`)

| Script | What / how | Inputs | Outputs |
|---|---|---|---|
| `n1_inference_final_ngl.py` | Re-runs the final model on the 5,044 NGL series (`rr.separate`) and keeps all four outputs | `patchformer_dataset.npz`, checkpoint | `../data/pred_final_ngl5044.npy` (S × 4 × T, mm) |
| `n2_analysis.py` | Statistics (§0) against all references; reference ceiling (ESMGFZ and a second model against the primary reference); time-scale split (NTAL/NTOL: 31-day running mean against the remainder; HYDL: seasonal fit against the remainder); signal strength; NGL against IGS | `pred_final_ngl5044.npy`, reference caches, `igs_stats.csv` | `../data/station_stats_ngl5044.csv`, `numbers.json` (Tables D.1, D.2) |
| `n3_coverage_amplitude.py` | Amplitude ratio as a function of the observed fraction of the 8,401-day window (NGL and IGS) | station statistics | `coverage_amplitude.json`, `coverage_amplitude_bins.csv` |
| `n4_masking_experiment.py` | 300 stations with ≥ 80 % coverage (seed 0) are re-run with everything before a cut date masked, keeping 100/60/40/20 % (masked days are treated exactly like gaps); compared on the days kept in the 20 % case | dataset, checkpoint, references | `masking_experiment.csv`, `masking_experiment_summary.csv` (Table 4.3) |

---

## 7. `08_external_validation` — independent references

### 7.1 EOST downloads (`eost/`)
All use plain HTTP to `loading.u-strasbg.fr` (CF frame) and skip files that already exist.

| Script | Product | Station list | Output |
|---|---|---|---|
| `download_era5_hydro_daily.py` | ERA5_hydro_daily (all ~10,700 stations) | server listing | `G:\ESMGFZ\EOST\ERA5\`; also the NGL–EOST match list `ngl_era5_station_matches.csv` |
| `download_merra2_hyd_daily.py` | MERRA2_hyd_daily (**HYDL reference**) | `ngl_era5_station_matches.csv` | `G:\ESMGFZ\EOST\Merra2\*.merra2` |
| `download_gldas2_daily.py` | GLDAS2_daily | same | `G:\ESMGFZ\EOST\GLDAS2\*.gldas2` |
| `download_ntal_common_stations.py` | ATMIB_daily, ERA5_IB_daily (**NTAL reference**), ERA5_TUGO_daily | `gldas2_station_names.csv` ∩ server listing | `G:\ESMGFZ\EOST\NTAL\<DS>\` + log |
| `download_ntol_common_stations.py` | ECCO2 (**NTOL reference**), GLORYS | same | `G:\ESMGFZ\EOST\NTOL\<DS>\` + `download_log.csv` |

### `eost/add_eost_hydl_reference_columns.py`
- **What:** adds `ERA5_HYDL_up_mm`, `GLDAS2_HYDL_up_mm` and `MERRA2_HYDL_up_mm` to each station's `*_source_separation.csv`. It can be re-run safely.
- **How:** EOST convention as in §0. Values are written **only on rows where that file has an HYDL prediction**, i.e. NGL-observed days. These columns are the HYDL reference later read for both NGL and IGS (see `provenance_and_limitations.md` §4, item 4).
- **Inputs and outputs:** `G:\ESMGFZ\EOST\{ERA5,GLDAS2,Merra2}`; the files in `G:\ESMGFZ\NGL_Cleaned_Data_SignalSeparated\` are updated in place.

### 7.2 IGS-625 statistics (`igs625/`)

#### `i1_stats_igs625.py`
- **What:** per-station statistics at the 625 IGS stations, those with ≥ 36 months of GRACE overlap, for HYDL, NTAL and NTOL: r, RMSE, relative RMSE, std ratio, classes, time-scale split, signal strength (reference variance / input variance) and coverage.
- **Inputs:** `series_igs_2000_2022.npz`, `pred_igs.npy`, `refs_*.npz`, `GRACE_integration/data/station_metrics_igs629.csv`, `patchformer_dataset.npz`.
- **Outputs:** `G:\Thesis\IGS625_RealGNSS_Report\data\station_stats_igs625.csv`, `numbers_igs625.json`.

#### `i3_coast_and_compare.py`
- **What:** distance to the coast from the CSR 0.25° land mask, with classes island, < 50 km, 50–300 km and > 300 km; agreement per class, NGL against IGS.
- **Outputs:** `coast_classes_compare.csv`, `figures/I8_coast_distance_compare.png`.

### 7.3 GRACE (`grace/`)

#### `g1_grace_loading_igs.py`
- **What:** elastic vertical loading from GRACE/GRACE-FO at the 629 IGS stations.
- **How:**
  - u_s(t) = Σ_i ρ_w·(h_i(t)/100)·A_i·G(ψ_is): a point mass at each 0.25° cell centre.
  - A_i = R²·Δλ·(sin φ_N − sin φ_S).
  - G(ψ) = Farrell (1972) Table A5, linearly interpolated, × 1e-12 / (a·ψ).
  - ρ_w = 1025 kg/m³ for CSR and 1000 kg/m³ for JPL.
  - Variants: CSR land; CSR land without Greenland and Antarctica; CSR ocean; JPL land, with and without ice sheets.
- **Inputs:** `G:\ESMGFZ\GRACE\input\CSR_GRACE_GRACE-FO_RL0603_Mascons_all-corrections.nc`, `..._LandMask.nc`, `Farrell_A5_Radial_Green_Function.csv`; the JPL RL06.3Mv04 CRI mascon file; IGS station coordinates.
- **Outputs:** `G:\Thesis\GRACE_integration\data\grace_loading_igs629.nc` (mm, one value per GRACE solution).

#### `g1b_nearfield_sensitivity.py`
- **What:** re-integrates land cells within ψ < 1° over 10 × 10 sub-cells, giving a near-field correction. The primary GRACE series includes it.
- **Outputs:** `grace_loading_igs629_nf.nc` (`CSR_land_noice_nearfield_delta`).

#### `g1c_frame_indicator.py`
- **What:** an order-of-magnitude indicator of the CM–CE frame difference, d_s = (Σ M_i r_i)·e_s / M_E. Diagnostic only.

#### `g2_compare_igs.py`
- **What:** monthly comparison at the IGS stations of the network HYDL estimate, the GNSS input, MERRA-2 and ESMGFZ against GRACE.
- **How:**
  - Each daily series is averaged over each GRACE solution window, using only days on which the station was observed (≥ 10 days).
  - Per station and pair (≥ 36 common months): r; r after detrending both series; relative RMSE and std ratio; annual amplitude ratio and phase lag from a joint mean + trend + annual + semi-annual fit; non-seasonal r; variance reduction.
  - Verification: CSR land + ocean against the EOST GRACE loading (nearest epoch within 10 days).
- **Inputs:** `pred_igs.npy`, `series_igs_2000_2022.npz`, `refs_HYDL_MERRA2.npz`, `patchformer_dataset.npz`, the g1/g1b outputs, `G:\ESMGFZ\EOST\GRACE_2`.
- **Outputs:** `station_metrics_igs629.csv`, `monthly_series_igs629.npz`, `paired_tests.json`, `verification_vs_EOST_GRACE_igs629.csv`.

#### `g4_numbers.py`, `g5_check_vs_msc_production.py`
- `g4_numbers.py`: every GRACE number of the text, recomputed and written to `numbers_quoted.json`.
- `g5_check_vs_msc_production.py`: g1's CSR land series against the MSc production output `G:\ESMGFZ\GRACE\output\station_hydl.nc`, written to `check_vs_msc_production.csv`.

#### `GRACE_HYDL_FINAL_PIPELINE.py`
- **What:** the MSc production GRACE pipeline, the reference implementation that g1 re-implements.
- **How:** CSR land cells → mass per cell → Farrell Green's function → station HYDL. It includes extensive validation checks and mascon-level diagnostics.
- **Outputs:** `G:\ESMGFZ\GRACE\output\station_hydl.nc`.

### 7.4 Thesis-revision statistics (`thesis_revision/`)

#### `r2_real_data.py`
- **What:** the final real-data numbers of Chapter 4. No inference.
- **How:**
  1. Table 4.1 with bootstrap 95 % confidence intervals of the station medians (10,000 resamples).
  2. The same with estimate and reference detrended.
  3. In-domain against out-of-domain stations: whether the station's 1° cell is among the 21,535 candidate cells (Table 4.2).
  4. Amplitude tracking: OLS of log std(estimate) against log std(reference) (Fig. 4.4 data).
  5. Paired Wilcoxon tests with Holm correction.
  6. GRACE diagnostics (Table 4.4).
- **Inputs:** `station_stats_igs625.csv`, the IGS series, predictions and references, `station_stats_ngl5044.csv`, the GRACE station metrics and monthly series, `per_cell_metrics.csv`.
- **Outputs:** `G:\Thesis\PoliMi_Thesis\revision\analysis\out\r2_*.csv`, `r2_numbers.json`, `r2_log.txt`.

#### `p1_realgnss_numbers.py`
- **What:** every number of the real-GNSS section and App. D, labelled with its population: IGS-625, NGL@625, NGL-5044 and MASK-300.
- **Outputs:** `G:\Thesis\GRACE_integration\data\numbers_realgnss.json`.

---

## 8. `09_figures_and_tables` — figure scripts

None of these scripts runs the model, except `plot_figS1_example_series_largefont.py`. Unless noted, the output PNG is byte-identical to the thesis figure.

| Script | Thesis figure | How / inputs |
|---|---|---|
| `closed_loop/plot_fig5_gain_coherence_v2.py` | (3.2, via make_ntol_dark) | Gain and coherence in 60 log period bins from `tableJ_coherence_mm_*`; gain drawn faint where coherence < 0.5; band limits at 7/30/120/400 days |
| `closed_loop/plot_compensation_fig_v4_split.py` | E.2 (and 3.1, via make_ntol_dark) | Pooled reconstruction-MSE decomposition and per-cell panel, from `tableM_verified_*` |
| `closed_loop/plot_results_rev_figs.py` | (E.5, E.7, via make_ntol_dark) | Latitude profile from `tableN_geo_bins`; recovery against variance ratio in 12 equal-population bins from `per_cell_metrics` |
| `closed_loop/make_ntol_dark_figs.py` | 3.1, 3.2, E.5, E.7 | Reads the three scripts above from their original paths, changes the NTOL colour (#56B4E9 → #D55E00), PNG only, and `exec()`s them. `--check` runs with the original colour to prove that only the colour differs |
| `closed_loop/plot_physical_units_figs.py` | E.3, E.4 | Periodograms (mm²/cpd) and MSE by day within the patch, from `tableJ_*` |
| `closed_loop/plot_figS1_example_series_largefont.py` | E.1 | Best, median and worst test cell by mean per-cell r; **re-infers** these cells with the checkpoint |
| `closed_loop/plot_maps_print_size.py` | E.6; source of 3.3 | Per-cell maps (r, relative RMSE; reference std, RMSE, amplitude ratio) from `per_cell_metrics`, at print size |
| `real_gnss/plot_tier_examples_3x3_final_v3.py` | (helper of 4.2) | `classes()` and `pick()`: representative station per class = closest to the class medians of r and relative RMSE, each scaled by its interquartile range, among stations with at least the median number of common days |
| `real_gnss/plot_igs_fig7.py` | 4.2 | Good, moderate and poor IGS examples for HYDL, NTAL and NTOL, from `igs_stats.csv`, `pred_igs.npy` and `refs_*.npz` |
| `real_gnss/i2_figures.py` | (4.1, D.1, via f1) | IGS-625 class and tier maps from `station_stats_igs625.csv` |
| `real_gnss/n5_figures.py` | D.3 | NGL-5044 class maps and report figures from `station_stats_ngl5044.csv` |
| `real_gnss/n6_fig_masking.py` | not used (Table 4.3 instead) | Masking-experiment figure |
| `real_gnss/p2_realgnss_figures.py` | 4.3, D.4 | r and std ratio against signal strength, time scales and coast distance; NGL against IGS r at 625 stations |
| `real_gnss/g3_figures.py` | C.1 (and 4.5, D.2 via f1) | GRACE annual-amplitude and correlation maps, station series, verification against EOST GRACE |
| `thesis_revision/f1_thesis_figures.py` | 2.1, 3.3, 4.1, 4.4, 4.5, D.1, D.2 | Re-tiles Fig. 3.3; edits the Stage-2 label of the framework figure; `exec()`s `i2_figures.py` and `g3_figures.py` with new output paths; draws amplitude tracking from `r2` output |

---

## 9. `11_final_run_outputs` — files of the final run

| File | Content |
|---|---|
| `best_patchformer_land_4src_direct_noise_8k2k.pt` | PyTorch `state_dict` of the final model (epoch 214, 550,656 parameters). Load as in §3. |
| `losses.csv` | One row per epoch (220): lr, seconds, and for train and val the total loss, mean correlation loss, reconstruction loss, and per-source MSE and correlation loss. |
| `run_summary.json` | Split sizes, best epoch, losses at the best epoch, λ_c, number of parameters, reconstruction RMSE per split, noise-vs-loading error correlation, noise file name. |
| `tables/cell_split.csv` | lat, lon and split for the 21,535 candidate cells. |
| `tables/per_cell_metrics.csv` | Per cell: lat, lon, split, σ (mm), reconstruction RMSE; and per source: reference and estimated std (mm), RMSE (mm), relative RMSE (%), r, amplitude ratio, variance share; plus r_mean4. |

---

## 10. `supplementary_experiments` — not used in the thesis

| File | What |
|---|---|
| `predecessor_runs/gnss_1d_patchformer_land_only_4src_noise_report_2.ipynb` | Earlier Colab run with the same design (21,519 candidates, 1,500 test cells); contains executed outputs. |
| `planned_not_reported/gnss_1d_patchformer_temporal_holdout.ipynb` | Planned temporal hold-out (train 2000–2014, test 2017–2022, 2,048-day windows); never run. |
| `planned_not_reported/gnss_1d_patchformer_spatial_block_validation.ipynb` | Planned 5-fold spatial-block cross-validation (10° blocks, 5° buffer); never run. |
| `planned_not_reported/reorigin_test_final.py` | Start-date test: a truncated record is kept on its true calendar position (aligned) or moved to index 0 (re-origin), on 1,000 test cells. Excluded from the thesis by the author's decision. |
| `unresolved_figure_generators/make_fig01_split.py` | Std maps of the loadings and the station map by record length; candidate for Figs. 1.1/1.2, no byte match. |
| `unresolved_figure_generators/make_fig02_framework.py`, `edit_fig02_framework.py` | Framework diagram (drawn / pixel-edited); candidates for the base drawing of Fig. 2.1. |
| `unresolved_figure_generators/make_fig_noise_maps.py`, `make_fig_noise_parameters.py` | Maps and histograms of κ and the white fraction from `station_noise_parameters.csv`; candidates for Fig. A.1. |

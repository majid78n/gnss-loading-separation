# Provenance and limitations

## 1. Where the files come from

All packaged files were copied with `shutil.copy2`, which keeps timestamps, from these original locations. For each file, the SHA-256 and modification time of the original were recorded before and after copying and were unchanged.

| Original directory | Content |
|---|---|
| `C:\Users\Majid\Downloads\` | Colab notebooks (final training notebook; predecessor and planned notebooks) |
| `G:\Thesis\Code\gnss_source_separation\experiments\` | daily export and 1° regridding |
| `G:\Focus_Meeting\` (+ `igs_real_gnss\`, `temporal_generalization_study\`) | noise statistics, model module, real-GNSS runs, NGL dataset builder |
| `G:\ESMGFZ\Closed-loop Results\` | local closed-loop analyses and figure scripts |
| `G:\ESMGFZ\`, `G:\ESMGFZ\EOST\*`, `G:\ESMGFZ\GRACE\code\` | EOST downloaders and reference columns; MSc GRACE production pipeline |
| `G:\GNSS\`, `G:\GNSS\NGL_Data\` | NGL download, cleaning/detrending, residual computation |
| `G:\GNSS_Pipeline_v2\{experiments, offset_pipeline}\` | NOT jump detection v3 and its helper package |
| `G:\MSc_Research_Reconstruction\audit\recovered_scripts\` | `fix_reported_offsets.py` (recovered) |
| `G:\Thesis\{NGL5044_RealGNSS_Report, IGS625_RealGNSS_Report, GRACE_integration}\code\` | real-GNSS and GRACE reports (Nov 2026) |
| `G:\Thesis\PoliMi_Thesis\revision\analysis\` | thesis-revision tables and figures (1 Dec 2026) |
| `G:\Paper_LaTeX\figures\`, `G:\Thesis\Paper\figures\` | unresolved figure-generator candidates |

## 2. Evidence that the final model code is the one used

The four checks below link `05_training/gnss_1d_patchformer_closed_loop_final.ipynb` to the final run `patchformer_land_4src_direct_noise_8k2k`:

1. **Naming:** the notebook's `exp_name` and the set of tables and figures it writes equal the content of the Colab export `patchformer_land_4src_direct_noise_8k2k-20261027T094203Z-1-001.zip`.
2. **Checkpoint:** the checkpoint in that zip and the local checkpoint are byte-identical (SHA-256 `cdda5d2f…93188a15`). It loads with `strict=True` into the notebook's `PatchFormer` class (550,656 parameters). It also loads into the local copy in `04_model`, which has the same keys.
3. **Training log:** `losses.csv` has 220 epochs with the minimum validation loss at epoch 214, which equals `run_summary.json`. The hyper-parameters in `run_summary.json` equal the notebook's `CFG` and thesis Table B.1.
4. **Split:** the notebook's candidate rule was re-run on the local NetCDF files:
   - the noise cube's `generated` mask;
   - finite values on day 0;
   - HYDL not constant over its first 365 days.
   Followed by the seed-0 `choice`/`permutation` split, it reproduced `tables/cell_split.csv` exactly: 21,535 candidates, 8,000 train, 2,000 val, 11,535 test.

The figure scripts were linked by SHA-256 equality between their PNG outputs and the figure files of the final thesis build (`Final_Revision_3/02_WORKING/figures`); see `workflow_map.md` §3.

## 3. Missing or reconstructed code

| Step | What exists | What is missing |
|---|---|---|
| Final synthetic-noise generation (Hector 2.1, direct on 1° land cells) | `Noise_1deg_Hector_direct.nc` / `_rechunked.nc` with global attributes (d_input 0.48, white_fraction_input 0.292, powerlaw 0.708, sigma_drive_mm 4.32) | Generator script, Hector control files, logs. Searched C:, D:, G:, OneDrive and Downloads by file name and attribute names. |
| Bicubic interpolation of the ESMGFZ 0.5° grids to the stations | `G:\ESMGFZ\DAILY_VERTICAL_05deg\Interpolated_Loadings_to_Common_Stations\*_loadings_bicubic.csv` | script |
| Per-station residual files (input of noise statistics and dataset builder) | `G:\Focus_Meeting\Stations_residuals\*.csv`; `02_noise_generation/residual_inputs/*.py` compute the same quantity in other files | writer script |
| IGS combined-series download | `G:\ESMGFZ\IGS_combination_crd\` with `download_log*.txt`, `stations_to_download.txt` | script |
| NGL selection `NGL_09` → `NGL_09\Common_with_EOST` (5,044) and copy of the NOT output to `G:\ESMGFZ\Common_with_EOST_Fast` | directories and counts | scripts |
| NGL reported-offset correction | `fix_reported_offsets.py` recovered **verbatim from a Claude Code session transcript** (header documents this) | original file on disk |
| Executed Colab notebook | outputs of the run | local notebook copy has no cell outputs |
| Generators of thesis Figs. 1.1, 1.2, A.1 and the base drawing of Fig. 2.1 | candidates in `supplementary_experiments/unresolved_figure_generators/` | no candidate output is byte-identical to the thesis figure |

## 4. Differences between code and thesis

These are recorded only. No code was changed.

1. **Noise driving amplitude.** The thesis states σ_d = 5.13 mm; the noise file attribute `sigma_drive_mm` is 4.32 mm. Author decision, recorded and not re-opened here.
2. **Candidate mask.** The training candidates come from the noise cube's `generated` mask (21,535 cells). This differs by 43 cells from the GLOBE land mask (21,546), which the thesis acknowledges. The notebook also requires finite values on day 0 and a non-constant HYDL series over the first 365 days; this does not change the count.
3. **Normalisation ε.** The ε in sd + ε is 1e-6 **m** in training and 1e-6 in **mm** units for real data (`separate_grid`). The effect is negligible.
4. **MERRA-2 HYDL reference at IGS stations.** It is read from the NGL `*_source_separation.csv` files. There, `add_eost_hydl_reference_columns.py` wrote it only on rows with a prediction of an earlier model, i.e. NGL-observed days. Check: 0 MERRA-2 values outside the NGL mask; median 5,491 reference days vs 5,541 IGS observed days. The thesis does not state this restriction.
5. **NOT jump detection v3.** `config.py`, `iterate.py` and `merge.py` were modified on 29 Sep 2026, after the chain-3 production run on 9 Sep 2026. The packaged version may differ from the one that produced `Common_with_EOST_Fast`.
6. **Bitwise reproducibility.** Seeds are fixed, but `torch.use_deterministic_algorithms` / cuDNN determinism is not set.
7. **PDF output.** The training notebook and some plotting scripts save PDF copies next to the PNGs. The thesis uses the PNGs.
8. **Section numbers.** Comments in the notebook cite the companion paper's sections (e.g. "Sect. 3.3", "Eqs. 11-12"), not the thesis numbering (Ch. 2).
9. **Calendar and positional-shift diagnostics.** These are present in the notebook (`tableF`) and in `closed_loop_calendar_diagnostics.py` (`tableG`), and are excluded from the thesis by author scope decision. The scripts are kept whole.
10. **Station split in `build_patchformer_dataset.py`.** Its seed-42 station split belongs to a superseded station-trained model and is not used by the final model.

## 5. Data not included

No NetCDF, GNSS archive or array (`.npy`/`.npz`) is in this package; see `10_environment/environment_notes.md` for locations.

On the author's decision (2 Dec 2026), `11_final_run_outputs/patchformer_land_4src_direct_noise_8k2k/` contains byte-identical copies of five files of the final run:
- the checkpoint `best_patchformer_land_4src_direct_noise_8k2k.pt` (4.3 MB, SHA-256 `cdda5d2fca42f0ef5230d8b108a3f2c6ee31fbbe632f9ee0ccbbaa0b93188a15`);
- `losses.csv`;
- `run_summary.json`;
- `tables/cell_split.csv`;
- `tables/per_cell_metrics.csv`.

The derived tables (A–O) of the run folder are not included.

External datasets and their licences:
- ESMGFZ loading models (GFZ);
- NGL time series (geodesy.unr.edu);
- IGS repro3/IGS20 combined solutions;
- EOST Loading Service (CC BY 4.0);
- CSR and JPL GRACE/GRACE-FO mascons.

## 6. Security and privacy

- No credentials, tokens, keys, `.netrc`, SSH/VPN configuration or `.git` directories were copied. `G:\Thesis\Overleaf_paper` was not touched.
- A regex scan of all packaged code for keys, tokens, passwords, bearer headers and URLs with embedded credentials found only the word "token" in comments ("one token per patch").
- The predecessor notebook in `supplementary_experiments/predecessor_runs/` contains executed Colab outputs (training logs and figures; "Mounted at /content/drive"). No personal data was found in them.
- Paths in the code reveal the Windows user folder name (`C:\Users\Majid\...`), e.g. the cartopy cache path in two scripts and the checkpoint paths in `04_model`. These were left unchanged, because originals must not be modified.

# Environment notes

## Two execution environments

| | Final training (stage C/D/E/F) | All other packaged scripts |
|---|---|---|
| Where | Google Colab, notebook `05_training/gnss_1d_patchformer_closed_loop_final.ipynb` | Author's Windows machine (drive `G:`) |
| Python | Colab default (version not recorded) | 3.13.3 (`C:\Python313`) |
| PyTorch | Colab CUDA build (version not recorded) | 2.7.0 CPU wheel (`2.7.0+cpu`) |
| Hardware | Colab GPU (type not recorded; the notebook uses `cuda` if available) | CPU only |
| Extra installs | The notebook runs `!pip install netCDF4 xarray cartopy` and uses `google.colab.drive.mount` | see `requirements.txt` |

The final run directory is `patchformer_land_4src_direct_noise_8k2k`, exported from Colab on 27 Oct 2026. It holds no record of the Colab package versions or of the GPU type. `requirements.txt` therefore lists only the versions observed on the local machine.

## External software that is not in this package

- **Hector 2.1** (Bos et al.): the synthetic-noise cube `Noise_1deg_Hector_direct.nc` has the global attribute "Direct Hector 2.1 synthetic noise on 1-degree land cells". Its generation script, Hector control files and logs were not found (see `documentation/provenance_and_limitations.md`). No packaged script calls Hector. `02_noise_generation/noise_direct_1deg_analysis.py` re-implements the Hector power-law/white PSD in NumPy to validate the cube.
- **Natural Earth shapefiles** (via cartopy): two scripts point to a user-local cartopy cache under `C:\Users\<user>\.local\share\cartopy\...`. On another machine, cartopy downloads these files automatically.

## Data (not included) and checkpoint (included)

The final checkpoint and four small run files are included in `11_final_run_outputs/patchformer_land_4src_direct_noise_8k2k/`: `losses.csv`, `run_summary.json`, `tables/cell_split.csv`, `tables/per_cell_metrics.csv`. All other data are not included: no NetCDF files, GNSS series, arrays or other model outputs. The scripts read them from absolute paths on drive `G:`. The table below lists the main locations; `code_inventory.csv` gives the inputs of each script.

| Item | Location on the author's machine | Size / note |
|---|---|---|
| ESMGFZ NTAL/NTOL/HYDL, 1°, daily, 2000-2022 | `G:\ESMGFZ\DAILY_VERTICAL_1deg\{NTAL,NTOL,HYDL}_1deg.nc` (identical copies in `G:\ESMGFZ\UNET`; Colab: `MyDrive/Thesis/Experiment_1D`) | `up(time=8401, lat=180, lon=360)`, metres |
| Synthetic noise (final) | `G:\ESMGFZ\DAILY_VERTICAL_1deg\Noise_1deg_Hector_direct.nc` and `..._rechunked.nc` (used by training) | attributes: d_input 0.48, white_fraction_input 0.292, sigma_drive_mm 4.32 |
| Final checkpoint (**included**) | `G:\ESMGFZ\Closed-loop Results\patchformer_land_4src_direct_noise_8k2k\best_patchformer_land_4src_direct_noise_8k2k.pt`; copy in `11_final_run_outputs/` | 4,321,611 bytes; SHA-256 `cdda5d2fca42f0ef5230d8b108a3f2c6ee31fbbe632f9ee0ccbbaa0b93188a15`; epoch 214; 550,656 parameters |
| Run tables | same run folder, `tables/` | `losses.csv`, `run_summary.json`, `cell_split.csv`, `per_cell_metrics.csv` **included**; derived tables A-O (incl. tableH, tableJ, tableM, tableN) not copied |
| NGL station dataset | `G:\Focus_Meeting\patchformer_dataset.npz` | 5,044 stations × 8,401 days |
| IGS combined series | `G:\ESMGFZ\IGS_combination_crd\{plh, soln_IGc20.snx, sitelogs.snx}` | download script missing |
| EOST loading series | `G:\ESMGFZ\EOST\{Merra2, NTAL\<DS>, NTOL\<DS>, ERA5, GLDAS2, GRACE_2}` | from loading.u-strasbg.fr (CC BY 4.0) |
| GRACE mascons | `G:\ESMGFZ\GRACE\input\CSR_GRACE_GRACE-FO_RL0603_Mascons_all-corrections.nc`, LandMask, `Farrell_A5_Radial_Green_Function.csv`; JPL RL06.3Mv04 CRI in `G:\GNSS\GRACE_Validation\raw_mascon_cri\` | |
| NGL raw series | `G:\NGL_09` (.tenv3), `G:\GNSS\NGL_Data\_meta\{steps.txt, DataHoldings.txt}` | from geodesy.unr.edu |

## What can and cannot be executed

Static checks only were run (see `documentation/code_audit_report.md`). No script was executed during packaging.

- **Cannot run without the data above.** Every packaged script reads data or writes output through absolute `G:\...` paths, or through Colab Drive paths in the notebooks.
- **Cannot run from this folder as is.** Scripts that import shared modules (`run_real_gnss_separation_2models`, `plot_hist_pred_true`, `run_real_gnss_final_merra2`, `compare_ntal_ntol_eost_134`, `plot_tier_examples_3x3_final_v3`, `run_igs_real_gnss`, `noise_fraction`) insert `G:\Focus_Meeting` or `G:\ESMGFZ\Closed-loop Results` into `sys.path`. To use the packaged copies instead, put these folders on `PYTHONPATH`:
  `04_model; 06_synthetic_evaluation; 07_real_gnss_application/ngl; 07_real_gnss_application/igs; 09_figures_and_tables/real_gnss; 02_noise_generation`.
  The NOT jump detector also needs `07_real_gnss_application/ngl/chain3` on `PYTHONPATH`, because it imports the packages `experiments` and `offset_pipeline`.
- `09_figures_and_tables/closed_loop/make_ntol_dark_figs.py` and `09_figures_and_tables/thesis_revision/f1_thesis_figures.py` `exec()` other plotting scripts from their original absolute paths.
- **Local inference:** several evaluation and real-GNSS scripts load the final checkpoint and run inference on the CPU. They were run that way by the author in Oct-Nov 2026. They were not re-run for this package.
- **Determinism:** the seeds are fixed (`torch.manual_seed(0)`, `numpy.random.default_rng(0)`). cuDNN determinism is not enforced (`torch.use_deterministic_algorithms` is not set), so a retraining on GPU reproduces the split exactly but is not guaranteed to reproduce the weights bit for bit.

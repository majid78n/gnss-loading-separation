# Code audit report

Audit date: 2 Dec 2026.
Scope: identify, verify, classify and package the code behind the MSc thesis (newest version: `G:\Thesis\PoliMi_Thesis\Final_Revision_3\03_FINAL\MSc_Thesis_Final_Introduction_Polished.docx`).
Method: read-only inspection of the original directories; hash comparisons of checkpoints, tables and figures; re-derivation of the training split; static checks of the packaged code. No training, inference or simulation was run.

## 1. Counts

`code_inventory.csv` has **129 rows**: **108 packaged files** and **21 rows for inspected material that was not packaged**. The 108 are 103 code/documentation files plus 5 files of the final run in `11_final_run_outputs/`: the checkpoint, `losses.csv`, `run_summary.json`, `cell_split.csv` and `per_cell_metrics.csv`, added on the author's decision.

| Classification | Packaged | Not packaged |
|---|---|---|
| FINAL — VERIFIED | 28 (23 code + 5 final-run files) | 0 |
| FINAL — PROBABLE | 37 | 0 |
| SUPPORTING | 34 | 5 |
| EXPERIMENTAL | 4 | 10 (groups) |
| DUPLICATE | 0 | 2 (groups) |
| UNRESOLVED | 5 (figure-generator candidates) | 4 (missing scripts) |

| Folder | Files |
|---|---|
| 01_data_preparation | 2 |
| 02_noise_generation | 6 |
| 04_model | 1 |
| 05_training | 1 |
| 06_synthetic_evaluation | 10 |
| 07_real_gnss_application | 42 (28 of them are the NOT jump detection and `offset_pipeline` packages) |
| 08_external_validation | 17 |
| 09_figures_and_tables | 15 |
| supplementary_experiments | 9 |
| 11_final_run_outputs | 5 (checkpoint + 4 run files, 17.7 MB) |

Classification rules:
- **FINAL — VERIFIED:** a byte-level or numerical link to the final run or the thesis. The script's output is byte-identical to a thesis figure; or it loads or reproduces the final checkpoint or split; or it reproduces a final result.
- **FINAL — PROBABLE:** the method, file names, attributes and timestamps are consistent with the thesis, but there is no byte-level link.
- **SUPPORTING:** a required import dependency, a verification script or a helper.
- **EXPERIMENTAL:** a predecessor, or not reported in the thesis.
- **DUPLICATE:** an identical or superseded copy.
- **UNRESOLVED:** the generator could not be identified, or the script is missing.

## 2. FINAL — VERIFIED files

| File | Evidence |
|---|---|
| `11_final_run_outputs/.../best_patchformer_land_4src_direct_noise_8k2k.pt`, `losses.csv`, `run_summary.json`, `tables/cell_split.csv`, `tables/per_cell_metrics.csv` | Byte-identical to the Colab export zip; checkpoint loads strictly; split reproduced from the NetCDF files |
| `05_training/gnss_1d_patchformer_closed_loop_final.ipynb` | Four independent checks (provenance §2): run name and outputs, checkpoint hash and strict load, losses/run summary, exact split reproduction |
| `06_synthetic_evaluation/recompute_physical_units.py` | its tableJ feeds Fig. 3.2 and Figs. E.3/E.4, which are byte-identical; Tables 3.1 (mm) and 3.2 |
| `06_synthetic_evaluation/verify_compensation.py` | its tableM feeds Figs. 3.1 and E.2, which are byte-identical |
| `07_real_gnss_application/igs/run_igs_real_gnss.py` | preprocessing matches Sect. 1.4.2; its outputs feed Fig. 4.2, which is byte-identical, and all IGS statistics |
| `07_real_gnss_application/ngl5044_report/n1_inference_final_ngl.py`, `n2_analysis.py`, `n4_masking_experiment.py` | n1 reproduces the original outputs to 3e-7 in r; n2 → Figs. D.3/D.4 byte-identical; n4 → Table 4.3 |
| `08_external_validation/igs625/i1_stats_igs625.py` | feeds Figs. 4.1, 4.3 and D.1, which are byte-identical |
| `08_external_validation/grace/g1_grace_loading_igs.py`, `g2_compare_igs.py` | g1 reproduces the MSc production output to 4e-4 mm; they feed Fig. C.1 (byte-identical) and Figs. 4.5/D.2 |
| `09_figures_and_tables/closed_loop/`: `make_ntol_dark_figs.py`, `plot_fig5_gain_coherence_v2.py`, `plot_compensation_fig_v4_split.py`, `plot_results_rev_figs.py`, `plot_physical_units_figs.py`, `plot_figS1_example_series_largefont.py`, `plot_maps_print_size.py` | PNG outputs byte-identical to Figs. 3.1, 3.2, E.1–E.7 |
| `09_figures_and_tables/real_gnss/`: `plot_igs_fig7.py`, `i2_figures.py`, `n5_figures.py`, `p2_realgnss_figures.py`, `g3_figures.py` | byte-identical to Figs. 4.2, 4.1 (via f1), D.3, 4.3/D.4, C.1 |
| `09_figures_and_tables/thesis_revision/f1_thesis_figures.py` | all seven outputs byte-identical to Figs. 2.1, 3.3, 4.1, 4.4, 4.5, D.1, D.2 |

## 3. Static checks performed (packaged copies)

| Check | Result |
|---|---|
| Syntax: `ast.parse` + `compile` of 98 `.py` files and the code cells of 4 notebooks (`!`/`%` magics neutralised) | **102 / 102 OK** |
| Third-party imports (AST scan) vs local installation | all installed locally (see `10_environment/requirements.txt`) except `google.colab` (Colab only); `global_land_mask` (1.0.0) is used only by the predecessor notebook |
| Local cross-imports | All resolved inside the package. The NOT v3 driver imports `offset_pipeline` and `experiments.not_jump_detection.run_not_station`, which were missing from the first copy pass. Found by resolving the import closure, then added: 15 files. |
| `sys.path` manipulation | 24 files modify `sys.path`: 15 insert absolute paths (`G:\Focus_Meeting`, `G:\ESMGFZ\Closed-loop Results`, `G:\Focus_Meeting\igs_real_gnss`); 9 insert a path relative to their own location (`compare_offset_sources.py` and the NOT package modules). |
| Hard-coded paths | 74 of 102 files contain absolute `G:\` / `C:\` or `/content/drive` paths. Main roots: `G:\Focus_Meeting`, `G:\ESMGFZ\{Closed-loop Results, UNET, DAILY_VERTICAL_1deg, EOST, GRACE, NGL_Cleaned_Data*}`, `G:\Thesis\{GRACE_integration, NGL5044_RealGNSS_Report, IGS625_RealGNSS_Report}\data`, `G:\GNSS\NGL_Data`, `G:\NGL_09`. |
| Hard-coded station lists / units | Station sets are read from files (`patchformer_dataset.npz`, `station_selection_all_features.csv`, EOST match lists), not hard-coded. The representative stations of Fig. 4.2 are chosen by rule (`pick`). Units: metres in the NetCDF files and the training normalisation; mm in all real-GNSS scripts and in `separate_grid`. |
| Seeds | training/split `seed=0` (numpy `default_rng`, `torch.manual_seed`); masking experiment seed 0; `build_patchformer_dataset.py` seed 42 (unused split). No cuDNN determinism flag. |
| Secrets (regex: key/token/password/secret/bearer/authorization/netrc/private-key headers/AWS/GitHub tokens/credential URLs) | 3 hits, all false positives (comment "token per patch"). No `.git`, `.netrc`, `.env` or key files copied. |
| Originals unchanged | SHA-256 and mtime of every original identical before and after copying (asserted per file); re-checked at the end of packaging (§6). |

**Not performed (by instruction):** execution of any script, import-time execution, training, inference, unit tests. The test files of the NOT packages (`test_not_algorithm.py`, `test_v3.py`) were copied but not run.

## 4. What cannot run as packaged

- **Every stage** needs the external data listed in `10_environment/environment_notes.md`.
- **Stage B noise generation** cannot be reproduced: the generator is missing.
- **The NGL chain** cannot be run end to end: the station-selection step, the copy step, the loading interpolation and the residual-file writer are missing. `fix_reported_offsets.py` exists only as a recovered copy.
- **The IGS run** needs the IGS series already downloaded: the download script is missing.
- **Training** needs Colab (or an edited `CFG.data_dir`/`out`) and a GPU for practical run times.
- **Local scripts** import the original module copies, unless `PYTHONPATH` is set as described in `environment_notes.md`. `make_ntol_dark_figs.py` and `f1_thesis_figures.py` `exec()` other scripts from their original absolute paths.

## 5. Inconsistencies between code and thesis

See `provenance_and_limitations.md` §4 for the full list of 10. The ones that matter most to a reader:
- **(1) σ_d:** 5.13 mm in the thesis vs 4.32 mm in the file attribute. Author decision, recorded only.
- **(4) MERRA-2 reference:** at the IGS stations it is restricted to NGL-observed days; not stated in the thesis.
- **(5) NOT v3:** the modules were edited after the production run.

Points where code and thesis agree:
- architecture: patch 32, d 128, 4 heads, 4 layers, d_ff 256, reflect padding to 8,416, 550,656 parameters;
- loss weights [1, 2, 1, 0.2] and λ (inverse training variances);
- optimiser, schedule, epochs, patience, seed;
- split sizes;
- per-cell normalisation;
- real-data normalisation with zero-filled gaps;
- the IGS and NGL preprocessing steps.

## 6. Final review

Final checks at the end of packaging:
- all 108 packaged files exist, and their SHA-256 values equal the originals;
- all originals were re-hashed: unchanged;
- no file in the package is a copy of another packaged file (checked by hash). The only identical hashes are three empty `__init__.py` package markers, which are required;
- every inventory row with a `packaged_path` exists on disk, and every packaged code file has an inventory row;
- `checksums.sha256` covers every file in the package except itself.

## 7. Remaining actions for the author

1. ~~Decide whether to include the final checkpoint and run tables.~~ Done on 2 Dec 2026: included in `11_final_run_outputs/`. The packaged scripts still reference the original checkpoint path; the README shows how to load the packaged copy.
2. Locate or re-write the Hector 2.1 noise-generation script, or state in the README that it is unavailable. This is the main reproducibility gap.
3. Confirm or replace the generator candidates for Figs. 1.1, 1.2, 2.1 (base drawing) and A.1.
4. Optionally recover the missing NGL steps (selection, interpolation, residual files) and the IGS download script from session transcripts, as was done for `fix_reported_offsets.py`.
5. Optionally replace absolute paths with a configuration file. This is a code change, so it was not done here.

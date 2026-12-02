# `thesis_reproduction/`: frozen archive of the thesis code

This folder holds the scripts and notebooks that produced the results, figures and tables of the thesis, **exactly as they were run**. Each file is a byte-identical copy of the author's working file; `checksums.sha256` lists its SHA-256.

> **Do not edit anything here.** To improve or extend the method, work in `src/loadsep/`. This archive exists so that every number in the thesis can be traced to the line of code that produced it.

## How this archive relates to the package

| | `thesis_reproduction/` | `src/loadsep/` |
|---|---|---|
| Purpose | Provenance: what was actually run | Re-use: run the method on your own data |
| Paths | Hard-coded paths of the author's machine (e.g. `G:/ESMGFZ/...`, `C:\Users\...`) | Everything comes from arguments or YAML |
| Data | Expects the author's folder layout | Documented inputs (`docs/data_requirements.md`) |
| Tested | No | `tests/`, CI, and `notebooks/verify_equivalence_colab.ipynb` |
| Formulas | Original | Ported unchanged; origins in `docs/code_map.md` |

The scripts will **not** run as they are on another machine, because every input path points at the author's drives. To re-run one, change the path constants at the top of the script. To run the method itself, use the package.

## Folder map

| Folder | Thesis part | Main content |
|---|---|---|
| `01_data_preparation/` | Sect. 2.1 | `export_global_daily.py` (sub-daily ESMGFZ → daily), `regrid_to_1deg.py` (0.5° → 1° conservative block mean) |
| `02_noise_generation/` | Sect. 2.2 | REML noise parameters of NGL residuals (`noise_fraction.py`), amplitude and κ maps, validation of the Hector noise cube (`noise_direct_1deg_analysis.py`), residual-input helpers |
| `04_model/` | Sect. 2.3, Ch. 4 | `run_real_gnss_separation_2models.py`: PatchFormer class, architecture constants and `separate_grid` (real-data inference). It is imported by the local inference scripts. |
| `05_training/` | Sect. 2.3, Ch. 3 | `gnss_1d_patchformer_closed_loop_final.ipynb`: the Colab notebook that trained the released checkpoint and wrote `results/final_run/` |
| `06_synthetic_evaluation/` | Ch. 3 | Closed-loop tables (physical units, compensation, geographic binning, calendar diagnostics) |
| `07_real_gnss_application/` | Sect. 1.4, Ch. 4 | NGL download, offset handling and jump detection (`ngl/chain3/`), dataset builder, IGS preprocessing and inference (`igs/run_igs_real_gnss.py`), 5,044-station report (`ngl5044_report/`) |
| `08_external_validation/` | Ch. 4, App. C | EOST reference downloads, IGS statistics, GRACE loading comparison, real-data tables of the revision |
| `09_figures_and_tables/` | all chapters | Plot scripts for the closed-loop figures, real-GNSS figures and the final thesis figure set |
| `10_environment/` | – | Package lists of the local machine |
| `supplementary_experiments/` | App., not in the main results | Temporal hold-out, spatial-block validation, earlier variants, and candidate generators for figures that could not be matched byte-for-byte |
| `documentation/` | – | Audit documents (see below) |

## Documentation of the archive

- `documentation/code_manual.md`: what each script does, how, and its inputs and outputs.
- `documentation/workflow_map.md`: the data flow from raw products to every thesis figure and table, and the figure-to-script table.
- `documentation/code_inventory.csv`: one row per file, with role, thesis section, and status (final / supporting / superseded).
- `documentation/provenance_and_limitations.md`: steps whose script was not recovered, and other known gaps.
- `documentation/code_audit_report.md`: the audit that selected these files from the working directories.

## Known gaps

These are listed in full in `documentation/provenance_and_limitations.md`. Summary:
1. **Noise cube.** The noise cube used for training (`Noise_1deg_Hector_direct_rechunked.nc`) was generated with the external Hector 2.1 software, and that generator script was not recovered. The package therefore contains a Python re-implementation (`loadsep.noise`). It is validated statistically but is not bit-identical (see `docs/verification.md`).
2. **Missing station steps.** The bicubic interpolation of the loading grids to the stations, the writer of the per-station residual files, the selection of the 5,044 EOST-matched stations, and the IGS download script are marked `[MISSING]` in the workflow map.
3. **Unmatched figures.** Thesis Figs. 1.1 and 1.2 could not be matched byte-for-byte to a script.

## Verifying the archive

```bash
cd thesis_reproduction
sha256sum -c checksums.sha256          # Linux / macOS / Git Bash
```

`README.md` and `checksums.sha256` themselves are not listed in `checksums.sha256`.

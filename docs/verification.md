# Verification: does the package reproduce the thesis?

The package was restructured from the thesis code. This page lists what has been checked, how, and what differs. Re-run any check yourself as described.

## Level 1 · Archive integrity (no data needed)

`thesis_reproduction/checksums.sha256` holds the SHA-256 of each of the 110 archived files. The archive is identical to the author's original working files and to the ETH code submission.

```bash
cd thesis_reproduction && sha256sum -c checksums.sha256
```

| Item | SHA-256 |
|---|---|
| `models/patchformer_thesis.pt` | `cdda5d2fca42f0ef5230d8b108a3f2c6ee31fbbe632f9ee0ccbbaa0b93188a15` |

## Level 2 · Unit tests (no data needed; CI on every push)

| Test | What it proves |
|---|---|
| `test_dataset.py::test_split_reproduces_thesis_cell_split` | The package's `split_cells` reproduces the thesis `cell_split.csv` exactly: the same 8,000 / 2,000 / 11,535 cells, in the same order. |
| `test_model.py` (checkpoint) | The released weights load into `loadsep.model.PatchFormer` with `strict=True`; the model has 550,656 parameters. |
| `test_model.py` (`model` marker) | The package model and a verbatim copy of the thesis notebook class give identical outputs for the same weights and input; the output shapes are correct for lengths that are not a multiple of the patch size. |
| `test_noise.py` | The expected noise variance is 40.37 mm² (thesis validation value); the simulated variance, white share and PSD slope agree with theory; the RNG streams are reproducible. |
| `test_preprocessing.py` | Steps, trend and outliers are recovered on synthetic series; the selection criteria are applied. |
| `test_metrics_inference.py` | `stats_vs` on known cases; the agreement classes; the gap handling and de-normalisation of `separate`. |
| `test_grid_config_sinex.py` | The thesis YAML equals the package defaults; unknown keys are rejected; daily means; 2 × 2 conservative weights; SINEX discontinuity parsing. |

```bash
pytest            # all tests
```

## Level 3 · End-to-end equivalence (needs the thesis data; Google Colab)

`notebooks/verify_equivalence_colab.ipynb` runs the thesis code from `thesis_reproduction/` and the package on the same inputs, and compares them. It writes `verification_report.json`.

| Check | Comparison | Pass criterion |
|---|---|---|
| A | network output, notebook class vs package, on real cells | identical (max abs. difference = 0) |
| B | candidate mask and split from the grids vs `cell_split.csv` | identical cells, same order |
| C | per-cell metrics of 500 test cells vs `results/final_run/tables/per_cell_metrics.csv` | PASS if \|Δr\| < 1e-3 and \|ΔRMSE\| < 0.01 mm (GPU arithmetic may differ slightly; otherwise CHECK) |
| D | `separate_grid` (thesis) vs `loadsep.inference.separate` vs the stored `pred_igs.npy` | identical values and identical NaN (gap) pattern |
| E | IGS `preprocess` (thesis) vs `robust_trajectory`, and the parsed steps | identical steps; values within 1e-9 mm |
| F | statistics of `loadsep.noise` vs the thesis noise cube | std within 0.1 mm and median PSD ratio within 5 % in the tested band |

**Status:** ☐ not yet run. After the run, commit `verification_report.json` to `results/verification/` and tick this box.

## Known differences

| # | Difference | Effect |
|---|---|---|
| 1 | The training noise cube was produced by Hector 2.1; the package noise is a Python re-implementation of the same model. | `make-noise` gives noise with the same statistics, not the same numbers. A retrained model will differ slightly from the released one. |
| 2 | The thesis text says σ_d = 5.13 mm; the cube attribute, and the package default, is 4.32 mm. | Documented; the package follows the file used for training. |
| 3 | GPU training is not bitwise deterministic (cuDNN). | Retraining gives a slightly different checkpoint and slightly different metrics. Use `train.deterministic: true` for repeatable runs on one machine. |
| 4 | NGL stations were preprocessed in the thesis with a separate chain (NOT jump detection). The package ships the IGS chain only. | NGL results of Ch. 4 can only be reproduced with `thesis_reproduction/07_real_gnss_application/ngl/chain3`. |
| 5 | The closed-loop spectral, calendar and positional-shift diagnostics are not in the package. | They remain in `thesis_reproduction/` (notebook sects. 8–10, `06_synthetic_evaluation`). |
| 6 | Some intermediate steps have no recovered script (see `thesis_reproduction/README.md`, Known gaps). | Their outputs are documented, but the steps cannot be re-run from code. |

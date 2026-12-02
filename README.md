# gnss-loading-separation

**Separating atmospheric, oceanic and hydrological loading from single-station GNSS vertical time series with a Transformer (PatchFormer).**

[![tests](https://github.com/majid78n/gnss-loading-separation/actions/workflows/tests.yml/badge.svg)](https://github.com/majid78n/gnss-loading-separation/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

This repository holds the code, the trained model and the run outputs of the MSc thesis
*Separation of Atmospheric, Oceanic, and Hydrological Loading from Single-Station GNSS Vertical Time Series with a Patch-based Transformer* (MSc in Geoinformatics Engineering, Politecnico di Milano, 2026; advisor G. Venuti; co-advisors B. Soja, B. Heller-Kaikov, L. Crocetti; research carried out at ETH Zürich).

Given one daily vertical GNSS position series, the model returns four series:

| Output | Meaning |
|---|---|
| **NTAL** | non-tidal atmospheric loading |
| **NTOL** | non-tidal oceanic loading |
| **HYDL** | continental hydrological loading |
| **Noise** | everything else: white and power-law noise |

The model uses no external loading model at inference time. It is trained in a *closed loop*:
1. Synthetic series are built from ESMGFZ loading grids and realistic synthetic noise, so the true components are known.
2. The network learns to undo the sum.

---

## Contents

- [Repository map](#repository-map)
- [Pipeline map](#pipeline-map)
- [Installation](#installation)
- [Quick start: your own GNSS stations](#quick-start-your-own-gnss-stations)
- [Retraining on your own grids](#retraining-on-your-own-grids)
- [Reproducing the thesis](#reproducing-the-thesis)
- [How trustworthy is this code?](#how-trustworthy-is-this-code)
- [Limitations](#limitations)
- [Citation, licence, contact](#citation-licence-contact)

---

## Repository map

```
gnss-loading-separation/
├── src/loadsep/              ← the installable package (use this)
│   ├── constants.py          sources, thesis calendar (2000-01-01 … 2022-12-31, 8,401 days)
│   ├── config.py             YAML experiment configuration (dataclasses, unknown keys rejected)
│   ├── io/                   readers: NetCDF grids, GNSS series (CSV, NGL tenv3, IGS plh), SINEX steps, EOST references
│   ├── data/                 grid preparation (daily mean, 0.5° → 1°), candidate cells, split, normalisation
│   ├── noise/                synthetic white + power-law noise (Hector model, Python)
│   ├── model/                PatchFormer + checkpoint loader
│   ├── training/             loss (variance-weighted MSE + correlation + reconstruction) and training loop
│   ├── evaluation/           closed-loop metrics; real-data statistics and agreement classes
│   ├── preprocessing/        real GNSS: steps, robust outliers, trend removal
│   ├── inference/            apply a model to real series with gaps
│   └── cli.py                `loadsep` command line
├── configs/                  closed_loop_thesis.yaml (exact thesis setup), closed_loop_small_test.yaml
├── models/                   patchformer_thesis.pt (released checkpoint) + MODEL_CARD.md
├── results/final_run/        training log, run summary, cell split, per-cell metrics of the thesis run
├── notebooks/                verify_equivalence_colab.ipynb, train_colab.ipynb
├── tests/                    pytest suite (CI on every push)
├── docs/                     the documentation (start with docs/README.md)
└── thesis_reproduction/      FROZEN byte-identical archive of the code behind every thesis figure/table
```

Further reading:
- a function-by-function map with the thesis origin of every function: [`docs/code_map.md`](docs/code_map.md);
- which script produced each thesis figure and table: [`docs/thesis_mapping.md`](docs/thesis_mapping.md).

## Pipeline map

```mermaid
flowchart TD
  subgraph S["1 · Closed loop (synthetic, known truth)"]
    A["ESMGFZ NTAL / NTOL (3-hourly) + HYDL (daily), 0.5°"] -->|loadsep prepare-grids| B["daily 1° grids<br/>NTAL_1deg.nc, NTOL_1deg.nc, HYDL_1deg.nc"]
    B -->|loadsep make-noise| N["noise grid<br/>white + power-law, d = 0.48"]
    B --> C["x = NTAL + NTOL + HYDL + Noise<br/>per land cell, normalised"]
    N --> C
    C -->|loadsep train| M["PatchFormer checkpoint<br/>models/patchformer_thesis.pt"]
    M -->|loadsep evaluate| E["per-cell r, RMSE, rel. RMSE<br/>(thesis Ch. 3)"]
  end
  subgraph R["2 · Real GNSS"]
    G["your daily vertical series<br/>(CSV / NGL tenv3 / IGS plh)"] -->|loadsep preprocess| P["steps + outliers + trend removed"]
    P -->|loadsep separate| O["NTAL, NTOL, HYDL, Noise in mm"]
    O -->|loadsep compare| V["r, RMSE, agreement class vs.<br/>independent references (EOST, GRACE …)<br/>(thesis Ch. 4)"]
  end
  M --> O
```

All commands, with their inputs and outputs, are described in [`docs/pipeline.md`](docs/pipeline.md).

## Installation

Python ≥ 3.10.

```bash
git clone https://github.com/majid78n/gnss-loading-separation.git
cd gnss-loading-separation
pip install -e .            # core: numpy, pandas, torch, netCDF4, pyyaml
pip install -e ".[dev]"     # + pytest, ruff
pytest                      # unit tests
```

GPU is optional for inference and strongly recommended for training. Details: [`docs/installation.md`](docs/installation.md).

## Quick start: your own GNSS stations

Use the released model on your own stations. Each station needs a daily vertical series inside 2000–2022 (see the calendar note below).

```bash
# 1. stations.csv has one column "station"; series/<STATION>.csv has columns date,up_mm
loadsep preprocess --stations stations.csv --series-dir series --out-dir work \
                   --discontinuities soln_IGc20.snx      # optional: known equipment / solution steps

# 2. separate
loadsep separate --checkpoint models/patchformer_thesis.pt \
                 --series work/preprocessed_series.csv --out work/estimates.csv

# 3. (optional) compare one component with a reference series you trust
loadsep compare --estimates work/estimates.csv --reference my_hydl_reference.csv \
                --component HYDL --out work/hydl_stats.csv
```

`estimates.csv` has the columns `station, date, NTAL_mm, NTOL_mm, HYDL_mm, Noise_mm`. The same steps are available from Python:

```python
import pandas as pd
from loadsep.model import load_checkpoint
from loadsep.inference import separate_table

model = load_checkpoint("models/patchformer_thesis.pt")
df = pd.read_csv("work/preprocessed_series.csv")           # station, date, up_mm
est = separate_table(model, df)                             # one row per station and observed day
```

> **Calendar.** The released model uses an absolute positional encoding, with patch 0 on 2000-01-01. The data are therefore placed on the 2000-01-01 … 2022-12-31 axis, and days outside it are dropped. To process other periods, retrain. See [`docs/data_requirements.md`](docs/data_requirements.md).

Step-by-step walkthrough: [`docs/quickstart.md`](docs/quickstart.md).

## Retraining on your own grids

```bash
loadsep prepare-grids --input-glob "ESMGFZ/NTAL/*.nc" --steps-per-day 8 --name NTAL \
                      --daily-out data/NTAL_05deg_daily.nc --regrid-out data/grids/NTAL_1deg.nc
# … the same for NTOL (8 steps/day) and HYDL (1 step/day)
loadsep make-noise --reference-grid data/grids/HYDL_1deg.nc --out data/grids/Noise_1deg.nc
# edit configs/closed_loop_thesis.yaml → data.files.Noise: Noise_1deg.nc
loadsep train    --config configs/closed_loop_thesis.yaml
loadsep evaluate --config configs/closed_loop_thesis.yaml
```

- Every hyper-parameter is in the YAML file, and each one is explained in [`docs/configuration.md`](docs/configuration.md).
- To train on Google Colab, use `notebooks/train_colab.ipynb`.

## Reproducing the thesis

| What | Where | Needs data? |
|---|---|---|
| Check the closed-loop numbers of Ch. 3 | `results/final_run/tables/per_cell_metrics.csv` | no |
| Check the training curve and the best epoch (214) | `results/final_run/losses.csv`, `run_summary.json` | no |
| Re-run the closed-loop evaluation with the released checkpoint | `loadsep evaluate --config configs/closed_loop_thesis.yaml` | ESMGFZ grids + noise cube |
| Retrain from scratch | `loadsep train …` | ESMGFZ grids + noise cube, GPU |
| See the exact code behind a figure or table | `thesis_reproduction/` + [`docs/thesis_mapping.md`](docs/thesis_mapping.md) | – |

Median closed-loop skill on the 11,535 test cells, computed from `results/final_run/tables/per_cell_metrics.csv`:

| | NTAL | NTOL | HYDL | Noise |
|---|---|---|---|---|
| correlation r | 0.91 | 0.94 | 0.95 | 0.97 |
| RMSE (mm) | 1.03 | 0.24 | 0.86 | 1.67 |
| relative RMSE (%) | 43.9 | 36.9 | 38.9 | 26.3 |

## How trustworthy is this code?

The aim is that a reader can check every claim. The evidence is summarised in [`docs/verification.md`](docs/verification.md):

1. **Provenance.**
   - `thesis_reproduction/` is the unchanged code that produced the thesis, with SHA-256 checksums.
   - `docs/code_map.md` links every package function to the thesis function it was ported from.
2. **Equivalence of package and thesis code.**
   - **Checked by the unit tests:**
     - the package's cell split reproduces the thesis `cell_split.csv` exactly (21,535 cells);
     - the checkpoint loads strictly into the package model (550,656 parameters);
     - the noise model reproduces the expected variance from the thesis validation (40.37 mm²).
   - **Checked by `notebooks/verify_equivalence_colab.ipynb`**, which needs the data and a GPU:
     - the network outputs of the package and the thesis code;
     - the per-cell metrics against `per_cell_metrics.csv`;
     - the real-data separation;
     - IGS preprocessing.
3. **Known differences** are stated, not hidden. The main one is that the training noise cube came from the external Hector 2.1 software; the package re-implements that model in Python. See [`docs/verification.md`](docs/verification.md#known-differences).

## Limitations

The short version (full list in [`docs/limitations.md`](docs/limitations.md)):
- **Calendar and sampling:** the released model is tied to the 2000–2022 daily calendar.
- **Training data:** it was trained on synthetic data. On real stations, agreement with independent references is lower than in the closed loop, and amplitude falls as data coverage drops (thesis Ch. 4).
- **Vertical only:** it handles the vertical component only.
- **Preprocessing:** offsets that are not removed beforehand leak into the estimates.

## Citation, licence, contact

- **Citation:** if you use this code or model, please cite the thesis and this repository (see [`CITATION.cff`](CITATION.cff)).
- **Licence:** the code is released under the [MIT licence](LICENSE).
- **Data:**
  - the ESMGFZ loading products, NGL/IGS GNSS data, and EOST references are **not** redistributed here, and keep their providers' terms;
  - see [`models/MODEL_CARD.md`](models/MODEL_CARD.md) for the provenance of the checkpoint.
- **Contact:** Rohollah Naeijian. Questions and bug reports: GitHub issues.

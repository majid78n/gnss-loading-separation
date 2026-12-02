# Installation

## Requirements

- Python 3.10 or newer (tested in CI on 3.10 and 3.12).
- Core dependencies, which `pip` installs: `numpy`, `pandas`, `torch`, `netCDF4`, `pyyaml`.
- Optional:
  - `[plots]` installs matplotlib;
  - `[dev]` installs pytest and ruff.

## Install

```bash
git clone https://github.com/majid78n/gnss-loading-separation.git
cd gnss-loading-separation
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

For a CPU-only machine, install the CPU build of PyTorch first. It is much smaller:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

## Check the installation

```bash
loadsep --help
pytest -m "not model"     # fast tests (seconds)
pytest                    # also the forward-pass tests of the network (about a minute on CPU)
```

`pytest` should report every test as passed.
- **Model checks.** The tests load `models/patchformer_thesis.pt` and verify that its weights match the package model exactly.
- **Split check.** The tests also verify that the package reproduces the thesis train/val/test split. That test compares against `results/final_run/tables/cell_split.csv`, so keep that file.

## Hardware

| Task | CPU | GPU |
|---|---|---|
| `separate` (a few hundred stations) | minutes | seconds |
| `evaluate` (21,535 cells) | hours | minutes |
| `train` (8,000 cells × 220 epochs) | not practical | a few hours (thesis: Colab GPU) |

## Exact thesis environment

`requirements-thesis.txt` lists the package versions of the machine that ran the local thesis scripts. The Colab training environment was not recorded. The package only needs the lower bounds in `pyproject.toml`.

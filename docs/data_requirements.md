# Data requirements

No data are distributed with this repository except the model and the run tables. This page says what each command expects as input.

## 1. Real GNSS series (`preprocess`, `separate`)

| Requirement | Detail |
|---|---|
| Component | Vertical (up) only |
| Sampling | Daily. Several values on the same day: the CSV reader keeps the last one. |
| Units | mm. Use `--scale-to-mm 1000` for metres. |
| Period (released model) | 2000-01-01 … 2022-12-31. Days outside are dropped. |
| Length | `preprocess` keeps a station only if it has ≥ 365 epochs, span > 3 years and completeness > 0.90 in the window (thesis Sect. 1.4.2). The thresholds are in `PreprocessConfig`. |

Accepted formats:
- **Generic CSV.** Use the `preprocess` options `--date-col` and `--value-col`. `separate` reads a long table with the columns `station,date,up_mm`.
- **NGL `.tenv3`:** `loadsep.io.read_tenv3` (up = `u0` + `__up`, date from the MJD column).
- **IGS combined `.plh`:** `loadsep.io.read_igs_plh` (ellipsoidal height).

Optional step files:
- **SINEX `+SOLUTION/DISCONTINUITY`** (e.g. IGS `soln_IGc20.snx`): position breaks (`P`).
- **Site-log SINEX** (e.g. `sitelogs.snx`): receiver and antenna changes.
- **Your own CSV** of `station,date` pairs: `--steps-csv`.

### Why the calendar matters

- **The constraint.** The PatchFormer adds an absolute sinusoidal positional encoding to each 32-day patch. Patch 0 is the first day of the training window, 2000-01-01. The released model therefore expects each value at its own calendar position on that axis. `loadsep.inference.place_on_calendar` does this.
- **Gaps.** Missing days are set to 0 after centring, as in the thesis.
- **Coverage.** The estimates lose amplitude as coverage drops (thesis Sect. 4.3).
- **Other periods.** For data outside 2000–2022, retrain with a config whose grids cover your period.

## 2. Loading grids (`prepare-grids`, `train`, `evaluate`)

The closed loop needs four NetCDF files on the **same** regular lat/lon grid and the **same** daily time axis:

| Key | Thesis file | Content |
|---|---|---|
| `NTAL` | `NTAL_1deg.nc` | non-tidal atmospheric loading, vertical |
| `NTOL` | `NTOL_1deg.nc` | non-tidal oceanic loading, vertical |
| `HYDL` | `HYDL_1deg.nc` | hydrological loading, vertical |
| `Noise` | `Noise_1deg_Hector_direct_rechunked.nc` | synthetic noise (or the output of `loadsep make-noise`) |

Each file must have:
- variables `lat`, `lon` and a data variable (default `up`) with dims `(time, lat, lon)`;
- a `units` attribute of `m` or `mm` on the data variable. If it is missing, the global attribute `noise_unit` is used, and if that is missing too, metres are assumed;
- cells outside the domain (ocean) stored as NaN.

The noise file may also hold `generated (lat, lon)` (uint8). Cells with 0 are excluded.

Candidate cells are those where all four sources are finite on day 0 and HYDL is not constant over its first 365 days (`loadsep.io.grids.candidate_mask`). The thesis grid gives 21,535 candidates.

### Where the thesis grids came from

- **ESMGFZ loading products** (GFZ Potsdam, Dill & Dobslaw), 0.5°, centre-of-figure frame:
  - NTAL and NTOL: 3-hourly;
  - HYDL: daily.
- **Processing:** `loadsep prepare-grids` averaged them to daily values and regridded them to 1° by 2 × 2 conservative block means.
- **Access and licence:** obtain the products from GFZ under their terms. They are not redistributed here.

## 3. Reference series (`compare`)

`compare` takes a CSV with the columns `station,date,ref_mm`. The thesis used:
- EOST loading series (MERRA2_hyd, ERA5_IB, ECCO2; read with `loadsep.io.load_eost_up` / `best_eost`);
- GRACE-derived loading (scripts in `thesis_reproduction/08_external_validation/grace`).

At least 30 common days are needed per station.

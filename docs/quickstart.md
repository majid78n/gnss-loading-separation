# Quick start: separate your own stations

This walkthrough takes a folder of daily vertical series to the four separated components, using the released model.

## 0. Prepare the inputs

```
my_project/
├── stations.csv            # one column: station
└── series/
    ├── ABCD.csv            # columns: date,up_mm   (one row per day)
    └── EFGH.csv
```

- **Units.** If your heights are in metres, add `--scale-to-mm 1000`.
- **Formats.** For NGL `.tenv3` or IGS `.plh` files, convert them first with the readers in `loadsep.io` (example at the end).

## 1. Preprocess

```bash
loadsep preprocess --stations my_project/stations.csv --series-dir my_project/series \
                   --out-dir my_project/work
```

For each station, `preprocess` does the following (thesis Sect. 1.4.2; code `loadsep.preprocessing.robust_trajectory`):
1. Keeps the days in 2000-01-01 … 2022-12-31.
2. Fits an offset, a trend, annual and semi-annual terms, and a Heaviside step at each known discontinuity.
3. Rejects outliers iteratively: a point is an outlier only if it fails both the global 4 × MAD test and the local Hampel filter (half-window 7 days, 4σ).
4. Removes the offset, trend and steps. The seasonal signal is **kept**, because it is part of the loading signal.
5. Keeps the station only if completeness is > 0.90 and the span is > 3 years.

Outputs:
- `work/preprocess_inventory.csv`: one row per station, with its status, the number of outliers and steps, and the trend in mm/yr;
- `work/preprocessed_series.csv`: `station,date,up_mm`.

Add known discontinuities with `--discontinuities soln_IGc20.snx`, `--sitelogs sitelogs.snx` or `--steps-csv my_steps.csv`. Steps that are not removed propagate into the estimates.

## 2. Separate

```bash
loadsep separate --checkpoint models/patchformer_thesis.pt \
                 --series my_project/work/preprocessed_series.csv \
                 --out my_project/work/estimates.csv
```

For each station (code `loadsep.inference`):
1. The series is placed on the 8,401-day calendar.
2. It is centred and scaled using the observed days only; the unobserved days are 0.
3. The network is run on the full window.
4. The outputs are multiplied back by the station's standard deviation.
5. The values on the unobserved days are discarded.

Output `estimates.csv` has the columns `station,date,NTAL_mm,NTOL_mm,HYDL_mm,Noise_mm`. The four columns add up approximately to the centred input; the closed-loop reconstruction RMSE is about 4 % of the input standard deviation.

## 3. Compare with a reference (optional)

```bash
loadsep compare --estimates my_project/work/estimates.csv --reference my_hydl.csv \
                --component HYDL --out my_project/work/hydl_stats.csv
```

`my_hydl.csv` has the columns `station,date,ref_mm`. The output gives, per station:
- n, r, RMSE, relative RMSE (RMSE / std of the reference), and the std ratio;
- the agreement class of thesis Ch. 4, defined in the table below.

| Component | good | moderate |
|---|---|---|
| NTAL, HYDL | r > 0.7 and rel. RMSE < 0.7 | r > 0.5 and rel. RMSE < 1.0 |
| NTOL | r > 0.6 and rel. RMSE < 0.8 | r > 0.4 and rel. RMSE < 1.0 |

## The same in Python

```python
import pandas as pd
from loadsep.io import read_tenv3
from loadsep.preprocessing import robust_trajectory
from loadsep.model import load_checkpoint
from loadsep.inference import separate_table

raw = read_tenv3("ABCD.tenv3")                                  # date, up_mm
ser, info = robust_trajectory(raw.date, raw.up_mm, steps=[])
print(info)
df = pd.DataFrame({"station": "ABCD", "date": ser.index, "up_mm": ser.values})
est = separate_table(load_checkpoint("models/patchformer_thesis.pt"), df)
est.plot(x="date", y=["NTAL_mm", "NTOL_mm", "HYDL_mm"], subplots=True)   # needs matplotlib
```

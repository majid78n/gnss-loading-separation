# Results of the thesis run

`final_run/` holds byte-identical copies of the following outputs of the thesis training run `patchformer_land_4src_direct_noise_8k2k` (Google Colab, 27 Oct 2026):

| File | Content |
|---|---|
| `losses.csv` | Per epoch (220 rows): learning rate, epoch time, and for train and val the total loss, mean correlation loss, reconstruction loss, and per-source weighted MSE and correlation loss. |
| `run_summary.json` | Split sizes, best epoch, loss at the best epoch, λ_c, number of parameters, reconstruction RMSE per split, noise-vs-loading error correlation. |
| `tables/cell_split.csv` | lat, lon and split of the 21,535 candidate cells. The rows are in candidate order. |
| `tables/per_cell_metrics.csv` | Per cell: closed-loop metrics in mm and in normalised units (columns explained in `src/loadsep/evaluation/closed_loop.py`). |

They let anyone check the closed-loop results of thesis Ch. 3 without retraining, for example:

```python
import pandas as pd
m = pd.read_csv("results/final_run/tables/per_cell_metrics.csv")
m[m.split == "test"][["r_NTAL", "r_NTOL", "r_HYDL", "relrmse_pct_HYDL"]].median()
```

`verification/`: add here the `verification_report.json` written by `notebooks/verify_equivalence_colab.ipynb`.

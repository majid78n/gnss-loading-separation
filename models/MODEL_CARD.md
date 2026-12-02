# Model card: `patchformer_thesis.pt`

| | |
|---|---|
| File | `patchformer_thesis.pt` (PyTorch `state_dict`, 4,321,611 bytes) |
| SHA-256 | `cdda5d2fca42f0ef5230d8b108a3f2c6ee31fbbe632f9ee0ccbbaa0b93188a15` |
| Thesis run name | `patchformer_land_4src_direct_noise_8k2k` (original file name `best_patchformer_land_4src_direct_noise_8k2k.pt`) |
| Architecture | PatchFormer, patch 32, d_model 128, 4 heads, 4 layers, d_ff 256, dropout 0.1, 550,656 parameters (`loadsep.config.ModelConfig()` defaults) |
| Outputs | 4 channels: NTAL, NTOL, HYDL, Noise (same unit as the input after de-normalisation) |
| Training | Closed loop, Google Colab GPU, 220 epochs, best validation loss at epoch 214 (`results/final_run/losses.csv`) |

## Load

```python
from loadsep.model import load_checkpoint
model = load_checkpoint("models/patchformer_thesis.pt")      # strict load, eval mode
```

## What it was trained on

- **Inputs:** the sum of three ESMGFZ loading products and synthetic noise, on 1° land cells:
  - NTAL and NTOL: 3-hourly, averaged to daily;
  - HYDL: daily;
  - all regridded from 0.5° to 1° by a conservative block mean;
  - synthetic noise: white + power-law, Hector model, d = 0.48.
- **Period:** daily, 2000-01-01 to 2022-12-31 (8,401 days).
- **Cells:** 8,000 training and 2,000 validation cells, drawn at random from 21,535 candidate land cells.
- **Normalisation:** each series is centred and divided by its standard deviation.
- **Loss:** see `docs/method.md`.

## Intended use and limits

- **Calendar.** The positional encoding is absolute: patch 0 is 1 January 2000. The input must therefore be placed on that calendar (`loadsep.inference.place_on_calendar`). Days outside 2000–2022 are dropped, and unobserved days are zero-filled after centring.
- **Coverage affects amplitude.** The amplitude of the estimates falls as more of the window is unobserved (thesis Sect. 4.3, Table 4.3).
- **No real-GNSS training.** The model never saw real GNSS errors, such as unmodelled offsets, multipath or reference-frame effects, other than through the synthetic noise. On real stations, agreement with independent references (thesis Ch. 4) is lower than in the closed loop (Ch. 3).
- **Other regions, periods or sampling rates.** For these, retrain with `loadsep train` (see `docs/pipeline.md`).

## Data licences

The training data are derived from:
- ESMGFZ loading products (GFZ Potsdam);
- noise statistics of Nevada Geodetic Laboratory GNSS series.

Check the terms of those providers before redistributing data products derived from them.

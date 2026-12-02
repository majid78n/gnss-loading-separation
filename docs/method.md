# Method: equations ↔ code ↔ thesis

Each equation below gives the function that computes it and the thesis section that defines it. The symbols are those of the thesis.

## 1. Closed-loop data (thesis Sect. 2.1)

For each 1° land cell *i* and day *t* (2000-01-01 … 2022-12-31, L = 8,401):

  x_i(t) = NTAL_i(t) + NTOL_i(t) + HYDL_i(t) + n_i(t)            — `loadsep.data.dataset.normalize`

**Candidate cells** (`loadsep.io.grids.candidate_mask`). A cell is a candidate if:
- all four sources are finite on day 0;
- the noise `generated` flag is 1;
- the std of HYDL over the first 365 days is > 1e-9 m.

This gives 21,535 cells in the thesis.

**Split** (`loadsep.data.dataset.split_cells`):
1. sampled = `default_rng(0).choice(N, 10000, replace=False)`;
2. perm = `default_rng(0).permutation(10000)`;
3. train = sampled[perm[:8000]], val = sampled[perm[8000:]], and test = all other candidates (11,535).

**Normalisation** (`normalize`), per cell, with population statistics over the whole window:

  sd = std_t(x) + 1e-6,  x̃ = (x − mean_t x)/sd,  s̃_c = (s_c − mean_t s_c)/sd

The references s̃_c share the scale of the input, so the four normalised references add up to x̃.

## 2. Network (thesis Sect. 2.3.1)

`loadsep.model.PatchFormer`, 550,656 parameters:

| Step | Operation | Shape |
|---|---|---|
| pad | reflect-pad to a multiple of 32 | (B, 1, 8416) |
| embed | Conv1d(1, 128, kernel = stride = 32) | (B, 263, 128) |
| position | + sinusoidal PE, PE(p, 2k) = sin(p / 10000^{2k/128}), PE(p, 2k+1) = cos(…) | (B, 263, 128) |
| encoder | 4 × TransformerEncoderLayer (4 heads, d_ff 256, dropout 0.1, post-norm, ReLU) | (B, 263, 128) |
| unembed | Linear(128, 32 × 4) | (B, 263, 128) |
| reshape | to (B, 4, 8416), then crop | (B, 4, 8401) |

The position p is the absolute patch index from 2000-01-01. That is the reason for the calendar constraint (see [limitations.md](limitations.md)).

## 3. Synthetic noise (thesis Sect. 2.2, App. A)

`loadsep.noise.simulate`; Hector's driving-noise convention:

  n(t) = σ_d [ √φ_w · w(t) + √φ_pl · (h ∗ v)(t) ],  h_0 = 1, h_k = h_{k−1}(d + k − 1)/k

- w and v are independent N(0, 1) series.
- d = −κ/2 is the fractional-differencing parameter.
- The filter starts T0 = 1000 days before the first returned day.
- **Defaults** are the attributes of the thesis noise cube: d = 0.48, φ_w = 0.292, φ_pl = 0.708, σ_d = 4.32 mm.
- **Expected variance.** The expected sample variance over 8,401 days is 40.37 mm² (`expected_sample_variance`), which reproduces the thesis validation value.

**Provenance caveats.**
1. **Generator.** The cube used for training came from the external program Hector 2.1, and its generation script was not recovered. `loadsep.noise` is a re-implementation that matches its statistics, not its random numbers.
2. **σ_d.** The thesis text states σ_d = 5.13 mm, while the cube attribute is 4.32 mm. The package uses the value of the file that was actually used for training, 4.32 mm. See `thesis_reproduction/documentation/provenance_and_limitations.md`.

## 4. Loss (thesis Sect. 2.3.2)

`loadsep.training.loss.SeparationLoss`:

  L = mean_c(MSE_c · λ_c · w_c) + mean_c(w_c · (1 − r_c)) + 0.5 · MSE(Σ_c ŷ_c − x̃)

- λ_c = 1/(Var(s̃_c over the training cells and days) + 1e-8). The thesis values are NTAL 7.67, NTOL 80.64, HYDL 6.17 and Noise 1.46 (`results/final_run/run_summary.json`).
- w = [1, 2, 1, 0.2].
- r_c is the Pearson correlation along time, per series, averaged over the batch.

## 5. Training (thesis Sect. 2.3.3)

`loadsep.training.train`:
- **Optimiser:** Adam, learning rate 1e-3, with cosine annealing over 220 epochs.
- **Batches:** batch size 16; the batch order comes from `default_rng(0)`.
- **Initialisation:** `torch.manual_seed(0)` is called immediately before the model is built.
- **Stopping:** early stopping with patience 40. The checkpoint with the lowest validation loss is kept; in the thesis this was epoch 214.

## 6. Real data (thesis Sect. 1.4.2, 2.4)

**Preprocessing** (`loadsep.preprocessing.robust_trajectory`):

  y(t) = a + b t + Σ_{k=1,2} [c_k sin(2πk t) + d_k cos(2πk t)] + Σ_j o_j H(t − t_j) + ε

1. Fit the model by iterative least squares (at most 8 iterations).
2. Flag an outlier only if |ε| > 4 · 1.4826 · MAD globally **and** the Hampel filter (half-window 7, 4σ) flags it.
3. Refit, then remove a, b·t and the steps. The seasonal terms are kept.
4. Keep the station only if completeness is > 0.90 and the span is > 3 years.

**Separation** (`loadsep.inference.separate`):
1. Centre the series on the observed days and set the gap days to 0.
2. Compute sd as the RMS over the observed days, + 1e-6.
3. Compute ŷ = model(x̃) · sd.
4. Set the gap days to NaN.

## 7. Statistics (thesis Ch. 3, Ch. 4)

`loadsep.evaluation.metrics.stats_vs`. On the common days (at least 30), with both series centred:

  r = ⟨p r⟩/(σ_p σ_r),  RMSE = √⟨(p − r)²⟩,  rel. RMSE = RMSE/σ_r,  std ratio = σ_p/σ_r

The agreement classes are listed in [quickstart.md](quickstart.md#3-compare-with-a-reference-optional).

The closed-loop per-cell metrics (`loadsep.evaluation.closed_loop`) use the same definitions over the full window, in mm and in normalised units.

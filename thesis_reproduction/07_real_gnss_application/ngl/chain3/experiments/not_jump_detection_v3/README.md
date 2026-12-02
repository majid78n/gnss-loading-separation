# Version 3: iterative joint background + step regression

**Version 1** and **Version 2** are untouched. This is a new, separate
package. Nothing here overwrites their code or outputs.

## What actually changed vs. Version 2

Version 2's flaw (confirmed by this run): the background (trend +
annual + semiannual) was fit **once, globally, before any jump was
accounted for**. If the true series contains real level shifts, that
single global fit is contaminated by them and leaves systematic ramps
in the residual between jumps -- exactly what you observed for EDE_.

Version 3 fixes this the way the request specifies: background and
every currently-confirmed jump are estimated **in one regression**
(`model.py::fit_joint_model`), and that joint model is **refined
iteratively** -- each iteration's improved residual is searched again
with NOT, new candidates are validated, and the joint model is refit
with the updated step set, until nothing changes (`iterate.py`).
Nothing else about the method changed: same NOT engine (imported
directly from Version 1, not reimplemented), same validation philosophy
(SNR / persistence / slope-diagnostic / Delta-BIC) as Version 2, same
final correction rule (subtract only confirmed steps, never trend or
seasonal terms).

## Run

```
C:\Python313\python.exe experiments\not_jump_detection_v3\run_not_station_v3.py EDE_ up
C:\Python313\python.exe experiments\not_jump_detection_v3\compare_v1_v2_v3.py EDE_ up
```

Tests: `C:\Python313\python.exe -m unittest experiments.not_jump_detection_v3.test_v3 -v` (8/8 passing, including an end-to-end synthetic recovery test).

## Numerical result (EDE_ / up, 6631 observations, 2007-2026)

**Converged after 5 iterations** (cap was 8).

| iteration | candidates | confirmed | RMSE (mm) | MAD (mm) | BIC | model improvement (BIC) |
|---|---|---|---|---|---|---|
| 0 (background only, no steps) | 24 | 15 | 24.71 | 26.77 | 42585.0 | -- |
| 1 | 28 | 10 | 5.10 | 4.97 | 21779.7 | **20805.2** |
| 2 | 37 | 13 | 5.07 | 4.92 | 21660.9 | 118.8 |
| 3 | 38 | 13 | 5.00 | 4.84 | 21501.0 | 159.9 |
| 4 (converged) | 38 | 13 | 5.00 | 4.84 | 21501.0 | 0.0 |

Full table: `outputs/EDE__up_v3_iterations.csv`.

**Final: 4 confirmed jumps out of 38 distinct candidates ever seen**
(34 rejected):

| epoch | jump (mm) | SNR | persistence | ΔBIC |
|---|---|---|---|---|
| 2012-03-29 | +5.17 | 3.65 | 0.16 | 75.0 |
| 2014-12-23 | -91.95 | 32.45 | 0.01 | 17153.4 |
| 2020-12-02 | +3.97 | 3.42 | 0.36 | 30.3 |
| 2021-02-11 | -8.71 | 4.20 | 0.40 | 97.7 |

Final model: trend = **+0.271 mm/yr**, annual amplitude = **7.34 mm**,
semiannual amplitude = **1.17 mm**, final residual RMSE = **5.26 mm**,
MAD = **5.10 mm**.

## Comparison: V1 vs V2 vs V3 (EDE_/up)

| | V1 (raw→NOT) | V2 (detrend→NOT) | V3 (iterative joint) |
|---|---|---|---|
| NOT candidates | 24 | 25 | 38 (cumulative, deduplicated across iterations) |
| Confirmed jumps | n/a (no validation stage) | 6 | 4 |
| RMSE | 6.32 mm (own 25-segment fit, no seasonal model -- not directly comparable in kind) | 24.71 mm (background residual) | **5.26 mm** |
| Residual MAD | 6.24 mm | 26.77 mm | **5.10 mm** |
| Model parameters | 25 segment means | 6 (background only) | 10 (6 background + 4 steps) |
| Post-2018 candidates confirmed | n/a (13 raw, uncritical) | 2 (2020-12-02, 2021-02-11) | 2 (same 2 epochs) |

**V2's background-residual RMSE/MAD (24.71 / 26.77 mm) is numerically
identical to V3's own iteration-0 residual** -- confirmed directly by
recomputing it from each version's saved output. This is not a
coincidence: V2's one-shot global background fit *is* mathematically the
same operation as V3's starting point before any step is added. V3 then
reduces RMSE by ~5x (24.7 -> 5.0 mm) purely by iterating the joint fit,
using FEWER effective parameters than V1's raw piecewise-constant
approach (10 vs. 25) while fitting noticeably better (5.26 mm vs. 6.32
mm RMSE) -- i.e. Version 3 is both a better fit and a far more
parsimonious one.

---

## Scientific interpretation -- answering the 10 questions directly

**1. Did the residual ramps observed in Version 2 disappear?**
Yes, dramatically. Iteration 0's residual (`outputs/EDE__up_v3_diagnostic.png`,
Panel 2, top row) reproduces Version 2's ramp exactly (same RMSE/MAD to
2 decimal places, confirmed above). By iteration 1 the ramp is gone --
RMSE drops from 24.71 mm to 5.10 mm in a single step, and the residual
visually flattens to a stationary-looking noise band. Iterations 2-4
make only small further refinements (RMSE 5.10 -> 5.07 -> 5.00 mm) as
additional smaller candidates get incorporated.

**2. Did the estimated trend change after explicitly modeling the jumps?**
Substantially. Version 2's global (no-step) fit gave beta1 = **-7.28
mm/yr**, i.e. a strong apparent subsidence. Version 3's final joint fit
gives beta1 = **+0.271 mm/yr** -- essentially flat, and even the
opposite sign. This is the clearest possible demonstration that Version
2's trend estimate was an artifact: a single global line fit through a
series containing large discrete offsets is forced to slope through
them, manufacturing a fictitious secular trend where the truth is close
to stationary once the real jumps are accounted for separately.

**3. Did the estimated annual/semiannual amplitudes change?**
Only modestly: annual amplitude 7.30 mm (V2) -> 7.34 mm (V3);
semiannual 0.49 mm (V2) -> 1.17 mm (V3). The seasonal terms were much
less biased by the unmodeled jumps than the trend was -- expected, since
a few discrete level shifts primarily distort a *linear* trend fit
(which has no way to represent a step) far more than harmonic terms
that average over many annual cycles.

**4. Which candidates survived the iterative process?**
The one overwhelming jump (2014-12-23, -91.95 mm, SNR 32) survived
trivially. Three smaller ones also survived final validation:
2012-03-29 (+5.17 mm), 2020-12-02 (+3.97 mm), 2021-02-11 (-8.71 mm).

**5. Which candidates disappeared?**
34 of 38 distinct candidates ever detected across all 5 iterations were
rejected in the final Step-6 pass -- overwhelmingly on SNR (most in the
1-2.8 range, under the 3.0 threshold) once the residual noise floor
dropped to ~5 mm. Two of Version 2's SIX confirmed jumps did not survive
in Version 3: **2009-01-12** (was +9.14 mm in V2, SNR 5.60 -- in V3 it
is rejected on persistence, 0.51 >= 0.50, its magnitude having shrunk
once neighbouring jumps are properly separated out) and **2017-01-09**
(was -25.97 mm in V2, SNR 3.33 -- in V3 it's rejected outright on SNR,
2.83 < 3.00, because once the true -92 mm jump 2 years earlier is
correctly modeled as a single 2014-12-23 step rather than partly leaking
into the local trend, the residual near 2017 no longer shows a
significant discontinuity).

**6. Why were the post-2018 candidates accepted or rejected?**
18 post-2018 candidates were tested in total. 16 were rejected, all on
SNR (0.75-2.83, several also failing persistence or Delta-BIC) -- the
same statistical criteria applied uniformly across the whole record, not
a date rule. Two, **2020-12-02** and **2021-02-11**, passed all three
criteria (SNR 3.42/4.20, persistence 0.36/0.40, Delta-BIC 30.3/97.7) in
both Version 2 and Version 3. **Read the magnitudes carefully, though**:
in Version 2 these were estimated at **+39.89 mm and +39.73 mm** (both
sizeable, same sign, ~40 mm each); in Version 3, once properly separated
from the other jumps and the corrected trend, they shrink to **+3.97 mm
and -8.71 mm** -- an order of magnitude smaller, and no longer even the
same sign. This is itself direct evidence (see Q10) that Version 2's
estimate of these two was substantially an artifact of its biased
background. They remain formally "confirmed" in Version 3 because the
now-much-tighter ~5 mm noise floor still makes even a ~4-9 mm shift
statistically detectable (SNR just above 3) -- but they should be read
as small, borderline, and worth independent scrutiny (e.g. against
NGL's equipment log, which for EDE_ is empty) rather than as confidently
established ~40 mm offsets. That distinction -- statistically
significant but small and borderline vs. an obvious, overwhelming jump
like 2014-12-23 -- is exactly the kind of nuance this exercise was
meant to surface, and is reported here rather than smoothed over.

**7. Did the model converge?**
Yes, in 5 of the allowed 8 iterations, by the algorithm's own criterion
(confirmed-candidate set unchanged AND no new NOT detections between
iterations 3 and 4).

**8. Does the final residual look approximately stationary?**
Visually yes (Panel 2, bottom rows of `outputs/EDE__up_v3_diagnostic.png`):
flat around zero, no visible ramp or seasonal leakage, RMSE/MAD stable
at ~5 mm from iteration 1 onward. This is a reasonable noise floor for
a near-daily GNSS vertical series (broadly consistent with the ~2.7-4.2
mm MAD-based sigma0 estimates NOT itself used at various stages across
all three versions).

**9. Does the final corrected NGL series preserve the seasonal signal?**
Yes -- by construction (the correction formula only ever subtracts
`sum_k J_k * H(t-tau_k)`, never `background_mm`) and visually confirmed
in Panel 3: the annual wobble is clearly still present and unchanged in
the corrected series, only the four confirmed step discontinuities are
removed.

**10. Is there evidence that some previously detected changes were
artifacts of the biased global background model?**
Yes, directly: (a) the trend sign-flip (-7.28 -> +0.27 mm/yr) is only
explicable as a fitting artifact, not a real change in physical
subsidence rate; (b) two of Version 2's six confirmed jumps
(2009-01-12, 2017-01-09) do not survive in Version 3 once the
background is no longer biased; (c) the two post-2018 jumps that DO
survive both versions shrink by roughly 5-10x in magnitude (from ~40 mm
each to under 9 mm) once properly separated from the rest of the model
-- i.e. Version 2 wasn't purely wrong about their existence, but was
substantially wrong about their size, precisely because its background
estimate was contaminated by the other, larger, unmodeled jumps
elsewhere in the record.

### Are the confirmed magnitudes physically/statistically reasonable?
The dominant 2014-12-23 jump (-91.95 mm, SNR 32, ΔBIC ~17,153) is far
beyond any plausible noise or seasonal-aliasing explanation -- physically
consistent with a real antenna/monument/equipment event (though, as
established previously, undocumented in NGL's `steps.txt`, which has no
entries at all for EDE_). The three smaller jumps (5.17, 3.97, -8.71 mm)
are small but not implausible for GNSS vertical offsets (typical
antenna-height or receiver-firmware changes are commonly a few mm to a
few cm) -- their SNR (3.4-4.2) is modest, just above the chosen
threshold, so "statistically detectable at the 3-sigma-equivalent level"
is a fair characterization, not "unambiguous." This is consistent with
the answer to Q6: worth flagging as borderline rather than treating with
the same confidence as the 2014-12-23 event.

## Files

`config.py` (all thresholds, two-tier: loose while iterating, strict for
Step 6 final classification -- explicitly matching Version 2's own
final thresholds for comparability), `model.py` (joint regression,
leave-one-out ΔBIC), `candidate_ops.py` (SNR/persistence/slope
diagnostics, self-contained), `merge.py` (cross-iteration
de-duplication), `iterate.py` (the algorithm), `run_not_station_v3.py`
(driver + 5-panel figure), `compare_v1_v2_v3.py`, `test_v3.py` (8 tests).
Outputs in `outputs/`: `EDE__up_v3_iterations.csv`,
`EDE__up_v3_candidates.csv`, `EDE__up_v3_corrected.csv`,
`EDE__up_v3_summary.json`, `EDE__up_v3_diagnostic.png`.

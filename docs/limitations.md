# Limitations

Know these before using the released model on your data.

1. **Fixed calendar.**
   - **The constraint.** The positional encoding is absolute, with patch 0 on 2000-01-01. Each value therefore has to be at its own calendar position on the 8,401-day axis.
   - **Evidence.** Shifting the series in time degrades the separation strongly. This was tested in the thesis; see the calendar diagnostics, Table 3.4.
   - **Consequence.** Data after 2022-12-31 are dropped. To use them, retrain on grids that cover your period.
2. **Gaps reduce amplitude.**
   - **Why.** Unobserved days enter as zeros after centring, so a station with low coverage gives damped estimates.
   - **Evidence.** The masking experiment of thesis Sect. 4.3 (Table 4.3) quantifies the effect; coverage, rather than the model, controls most of the amplitude loss.
3. **Synthetic training.**
   - **What it was trained on.** The model learned from ESMGFZ loading plus synthetic white and power-law noise.
   - **What it never saw.** Real GNSS errors that the noise model does not describe: unremoved offsets, draconitic signals, reference-frame and multipath effects, and the uncertainty of the loading models themselves.
   - **Effect.** On real stations, agreement with independent references (thesis Ch. 4) is lower than in the closed loop (Ch. 3).
4. **Label = model.**
   - **What the labels are.** The "true" NTAL, NTOL and HYDL of training are ESMGFZ model fields. The network learns to reproduce those models from the sum.
   - **Consequence.** It inherits their assumptions, such as the centre-of-figure frame and the forcing data.
5. **Vertical, daily, single-station.**
   - The model handles the vertical component only, at daily sampling.
   - It uses no spatial information from neighbouring stations.
6. **NTOL is small.**
   - Inland, NTOL is often below 1 mm, so its relative errors are large even when its absolute errors are small.
   - The NTOL agreement thresholds are therefore looser (r 0.6/0.4, rel. RMSE 0.8/1.0).
7. **Preprocessing matters.** Offsets that are not in the step list leak into the components, usually into HYDL and Noise. Check `preprocess_inventory.csv` and the residuals.
8. **Noise model.** `make-noise` re-implements the noise model and is not the thesis generator; see [verification.md](verification.md#known-differences).

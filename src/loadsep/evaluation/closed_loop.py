"""Closed-loop evaluation of a trained model on all candidate cells (thesis Ch. 3).

For every candidate cell, in chunks: normalise (as in training), run the model, and compute
  per cell (written to tables/per_cell_metrics.csv, same columns as the thesis run):
      sigma_mm              per-cell std of the mixed synthetic observation (mm)
      recon_rmse_norm       RMS of (sum of the four estimates - input), normalised domain
      ref_std_mm_<S>        std of the centred reference (mm)
      est_std_mm_<S>        std of the estimate (mm)
      rmse_mm_<S>           RMSE (mm)
      relrmse_pct_<S>       100 * RMSE / std(reference)
      r_<S>                 Pearson correlation
      amp_ratio_<S>         std(estimate) / std(reference)
      var_share_<S>         variance of the normalised reference = share of the observation variance
      r_mean4               mean of r over the four outputs
  pooled over all cells and days of each split (tables/pooled_normalized.csv, tables/pooled_mm.csv):
      ref_std, RMSE, relRMSE_pct, pearson_r, amp_ratio, bias per component.

Origin: section 8 of the training notebook (`infer`, class `Pooled`, per-cell block); unchanged formulas. The
notebook's additional spectral, patch-position and positional-shift diagnostics are not ported; they are in
thesis_reproduction/ (notebook sections 8-10 and 06_synthetic_evaluation/recompute_physical_units.py).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch

from ..constants import M_TO_MM, SOURCES
from ..data.dataset import normalize
from ..model.patchformer import load_checkpoint
from ..training.trainer import prepare, resolve_device

N_SRC = len(SOURCES)
KEYS = ["ref_std_mm", "est_std_mm", "rmse_mm", "relrmse_pct", "r", "amp_ratio", "var_share"]


class Pooled:
    """Running sums for pooled statistics over cells and days (float64)."""

    def __init__(self):
        self.n = 0
        self.sp, self.st, self.spp, self.stt, self.spt, self.see = (np.zeros(N_SRC) for _ in range(6))

    def add(self, p, t):
        p, t = p.astype(np.float64), t.astype(np.float64)
        e = p - t
        self.n += p.shape[0] * p.shape[2]
        self.sp += p.sum((0, 2)); self.st += t.sum((0, 2))
        self.spp += (p ** 2).sum((0, 2)); self.stt += (t ** 2).sum((0, 2)); self.spt += (p * t).sum((0, 2))
        self.see += (e ** 2).sum((0, 2))

    def table(self) -> pd.DataFrame:
        n = self.n
        mp, mt = self.sp / n, self.st / n
        vp, vt = self.spp / n - mp ** 2, self.stt / n - mt ** 2
        cov = self.spt / n - mp * mt
        rmse = np.sqrt(self.see / n)
        return pd.DataFrame({"component": list(SOURCES), "ref_std": np.sqrt(vt), "RMSE": rmse,
                             "relRMSE_pct": 100 * rmse / np.sqrt(vt), "pearson_r": cov / np.sqrt(vp * vt),
                             "amp_ratio": np.sqrt(vp / vt), "bias": (self.sp - self.st) / n})


@torch.no_grad()
def infer(model, xn: np.ndarray, batch: int, device: str) -> np.ndarray:
    out = np.empty((len(xn), N_SRC, xn.shape[-1]), np.float32)
    for i in range(0, len(xn), batch):
        out[i:i + batch] = model(torch.from_numpy(xn[i:i + batch]).to(device)).cpu().numpy()
    return out


def evaluate(cfg, checkpoint=None, verbose: bool = True) -> pd.DataFrame:
    """Evaluate every candidate cell; writes the tables listed in the module docstring; returns per-cell metrics."""
    device = resolve_device(cfg.train.device)
    run = cfg.run_dir
    checkpoint = checkpoint or run / f"best_{cfg.name}.pt"
    model = load_checkpoint(checkpoint, cfg.model, device)
    prep = prepare(cfg, verbose)
    cand, ids, split_of = prep["cand"], prep["ids"], prep["split_of"]
    targets = cand["targets"]
    n_cand = len(split_of)
    cellm = {k: np.full((n_cand, N_SRC), np.nan) for k in KEYS}
    sigma_mm, recon = np.full(n_cand, np.nan), np.full(n_cand, np.nan)
    acc_n = {s: Pooled() for s in ("train", "val", "test")}
    acc_mm = {s: Pooled() for s in ("train", "val", "test")}
    t0 = time.time()
    for split in ("train", "val", "test"):
        for i in range(0, len(ids[split]), cfg.eval.chunk):
            cid = ids[split][i:i + cfg.eval.chunk]
            xn, tn, sd = normalize(targets[cid])
            pn = infer(model, xn, cfg.train.eval_batch, device)
            e = pn - tn
            ts, ps = tn.std(2), pn.std(2)
            tc, pc = tn - tn.mean(2, keepdims=True), pn - pn.mean(2, keepdims=True)
            r = (tc * pc).sum(2) / np.sqrt((tc ** 2).sum(2) * (pc ** 2).sum(2) + 1e-12)
            rmse = np.sqrt((e ** 2).mean(2))
            mm = sd * M_TO_MM
            cellm["ref_std_mm"][cid], cellm["est_std_mm"][cid] = ts * mm, ps * mm
            cellm["rmse_mm"][cid], cellm["relrmse_pct"][cid] = rmse * mm, 100 * rmse / ts
            cellm["r"][cid], cellm["amp_ratio"][cid], cellm["var_share"][cid] = r, ps / ts, ts ** 2
            sigma_mm[cid] = mm[:, 0]
            recon[cid] = np.sqrt(((pn.sum(1) - xn[:, 0]) ** 2).mean(1))
            acc_n[split].add(pn, tn)
            acc_mm[split].add(pn * mm[:, :, None], tn * mm[:, :, None])
        if verbose:
            print(f"[eval] {split}: {len(ids[split])} cells ({time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame({"lat": cand["lat"], "lon": cand["lon"], "split": split_of, "sigma_mm": sigma_mm,
                       "recon_rmse_norm": recon,
                       **{f"{k}_{s}": cellm[k][:, j] for k in KEYS for j, s in enumerate(SOURCES)}})
    df["r_mean4"] = df[[f"r_{s}" for s in SOURCES]].mean(1)
    df.to_csv(run / "tables" / "per_cell_metrics.csv", index=False)
    for name, acc in (("pooled_normalized", acc_n), ("pooled_mm", acc_mm)):
        pd.concat([acc[s].table().assign(split=s) for s in acc], ignore_index=True).to_csv(
            run / "tables" / f"{name}.csv", index=False)
    return df

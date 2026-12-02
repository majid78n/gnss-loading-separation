"""Training loss of the thesis (Sect. 2.3.2).

    L = mean_c( MSE_c * lambda_c * w_c ) + mean_c( w_c * (1 - r_c) ) + w_recon * MSE( sum_c y_hat_c - x )

  c          output channel (NTAL, NTOL, HYDL, Noise)
  MSE_c      mean squared error of channel c over the batch and the series (normalised domain)
  lambda_c   1 / (variance of the normalised reference of channel c over all training cells and days + 1e-8)
  w_c        source weights, thesis [1, 2, 1, 0.2]
  r_c        Pearson correlation between estimate and reference of channel c, per series, averaged over the batch
  last term  reconstruction: the four estimates must add up to the (normalised) input

Origin: training notebook, section 6 (`pearson`, `loss_terms`, `total_loss`); unchanged.
"""
from __future__ import annotations

import numpy as np
import torch


def variance_weights(T_train: np.ndarray) -> np.ndarray:
    """lambda_c from the normalised training references T_train (n, 4, L)."""
    var = np.array([T_train[:, j].astype(np.float64).var() for j in range(T_train.shape[1])])
    return 1.0 / (var + 1e-8)


def pearson(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    """(B, C, L) -> (B, C) correlation along the time axis."""
    pc, tc = pred - pred.mean(2, keepdim=True), tgt - tgt.mean(2, keepdim=True)
    return (pc * tc).sum(2) / torch.sqrt((pc ** 2).sum(2) * (tc ** 2).sum(2) + 1e-8)


def loss_terms(pred: torch.Tensor, tgt: torch.Tensor, x: torch.Tensor) -> dict:
    return dict(mse=((pred - tgt) ** 2).mean((0, 2)), corr=pearson(pred, tgt).mean(0),
                recon=((pred.sum(1) - x[:, 0]) ** 2).mean())


class SeparationLoss:
    """Callable holding lambda_c, w_c and w_recon."""

    def __init__(self, lam, w_src, w_recon: float, device="cpu"):
        self.w_var = torch.tensor(np.asarray(lam), dtype=torch.float32, device=device)
        self.w_src = torch.tensor(np.asarray(w_src), dtype=torch.float32, device=device)
        self.w_recon = float(w_recon)

    def total(self, t: dict) -> torch.Tensor:
        return (t["mse"] * self.w_var * self.w_src).mean() + (self.w_src * (1 - t["corr"])).mean() \
            + self.w_recon * t["recon"]

    def __call__(self, pred, tgt, x) -> torch.Tensor:
        return self.total(loss_terms(pred, tgt, x))

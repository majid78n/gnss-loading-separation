"""PatchFormer: patch-based Transformer encoder that maps one normalised GNSS vertical series to four series
(NTAL, NTOL, HYDL, Noise) of the same length.

Thesis reference: Sect. 2.3.1, Table B.1.
Origin: class `PatchFormer` of the training notebook (thesis_reproduction/05_training/...closed_loop_final.ipynb,
section 5) and of thesis_reproduction/04_model/run_real_gnss_separation_2models.py. The layers, their names and
their order are identical, so the released checkpoint loads with strict=True (tests/test_model.py).

Forward pass for an input x of shape (B, 1, L):
  1. reflect-pad L to a multiple of `patch` (8,401 -> 8,416 days = 263 patches for patch 32);
  2. Conv1d(1, d_model, kernel=stride=patch): one token per patch;
  3. add a sinusoidal positional encoding (absolute patch index; `pos.offset` shifts it, used only for diagnostics);
  4. n_layers x TransformerEncoderLayer(d_model, n_heads, d_ff, dropout), post-layer-norm, ReLU (PyTorch defaults);
  5. Linear(d_model, patch * n_src): each token is mapped back to `patch` values per source;
  6. reshape to (B, n_src, P * patch) and crop to L.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (Vaswani et al., 2017) over patch indices."""

    def __init__(self, d_model: int, max_len: int = 4096):
        super().__init__()
        p = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(p * div), torch.cos(p * div)
        self.register_buffer("pe", pe.unsqueeze(0))
        self.offset = 0  # in patches; 0 in training and in every reported result

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if self.offset + h.shape[1] > self.pe.shape[1]:
            raise ValueError(f"series has {h.shape[1]} patches; the positional encoding holds {self.pe.shape[1]}")
        return h + self.pe[:, self.offset:self.offset + h.shape[1]]


class PatchFormer(nn.Module):
    def __init__(self, n_src: int = 4, patch: int = 32, d_model: int = 128, n_heads: int = 4, n_layers: int = 4,
                 d_ff: int = 256, dropout: float = 0.1, max_patches: int = 4096):
        super().__init__()
        self.patch, self.n_src = patch, n_src
        self.embed = nn.Conv1d(1, d_model, kernel_size=patch, stride=patch)
        self.pos = PositionalEncoding(d_model, max_patches)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.unembed = nn.Linear(d_model, patch * n_src)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, 1, L) -> (B, n_src, L)
        L = x.shape[-1]
        x = F.pad(x, (0, (-L) % self.patch), mode="reflect")
        h = self.encoder(self.pos(self.embed(x).transpose(1, 2)))  # (B, P, d_model)
        y = self.unembed(h)
        B, P, _ = y.shape
        y = y.view(B, P, self.patch, self.n_src).permute(0, 3, 1, 2).reshape(B, self.n_src, P * self.patch)
        return y[..., :L]


def build_model(model_cfg, n_src: int = 4) -> PatchFormer:
    """PatchFormer from a `ModelConfig` (loadsep.config)."""
    return PatchFormer(n_src=n_src, patch=model_cfg.patch, d_model=model_cfg.d_model, n_heads=model_cfg.n_heads,
                       n_layers=model_cfg.n_layers, d_ff=model_cfg.d_ff, dropout=model_cfg.dropout,
                       max_patches=model_cfg.max_patches)


def load_checkpoint(path, model_cfg=None, device: str = "cpu") -> PatchFormer:
    """Build the network (thesis architecture unless `model_cfg` is given) and load a state_dict strictly.
    The model is returned in eval mode (dropout off)."""
    if model_cfg is None:
        from ..config import ModelConfig
        model_cfg = ModelConfig()
    model = build_model(model_cfg).to(device)
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

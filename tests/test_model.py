"""Network tests.

  checkpoint-marked tests load the released weights (no forward pass);
  model-marked tests run forward passes. They run in CI (GitHub Actions) and in the Colab verification notebook;
  the thesis author's local machine runs `pytest -m "not model"` by policy (no inference on that machine).
"""
from pathlib import Path

import pytest
import torch

from loadsep.config import ModelConfig
from loadsep.model import PatchFormer, build_model, count_parameters, load_checkpoint

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "models" / "patchformer_thesis.pt"


@pytest.mark.checkpoint
def test_released_checkpoint_loads_strictly():
    m = load_checkpoint(CKPT)
    assert count_parameters(m) == 550656
    assert not m.training


def test_parameter_count_of_thesis_architecture():
    assert count_parameters(build_model(ModelConfig())) == 550656


@pytest.mark.model
def test_forward_shape_and_padding():
    torch.manual_seed(0)
    m = PatchFormer(n_src=4, patch=8, d_model=16, n_heads=2, n_layers=1, d_ff=32, dropout=0.0).eval()
    for L in (64, 70, 8401 // 8):
        y = m(torch.randn(3, 1, L))
        assert y.shape == (3, 4, L)


@pytest.mark.model
def test_matches_thesis_notebook_class():
    """Same weights -> identical output as the class defined in the thesis notebook (copied verbatim below)."""
    from types import SimpleNamespace

    import numpy as np
    import torch.nn.functional as F
    from torch import nn

    N_SRC = 4

    class PositionalEncoding(nn.Module):
        def __init__(self, d_model, max_len=4096):
            super().__init__()
            p = torch.arange(max_len).unsqueeze(1)
            div = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
            pe = torch.zeros(max_len, d_model)
            pe[:, 0::2], pe[:, 1::2] = torch.sin(p * div), torch.cos(p * div)
            self.register_buffer('pe', pe.unsqueeze(0))
            self.offset = 0

        def forward(self, h):
            return h + self.pe[:, self.offset:self.offset + h.shape[1]]

    class NotebookPatchFormer(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            d = cfg.d_model
            self.patch = cfg.patch
            self.embed = nn.Conv1d(1, d, kernel_size=cfg.patch, stride=cfg.patch)
            self.pos = PositionalEncoding(d)
            layer = nn.TransformerEncoderLayer(d, cfg.n_heads, cfg.d_ff, cfg.dropout, batch_first=True)
            self.encoder = nn.TransformerEncoder(layer, cfg.n_layers)
            self.unembed = nn.Linear(d, cfg.patch * N_SRC)

        def forward(self, x):
            L = x.shape[-1]
            x = F.pad(x, (0, (-L) % self.patch), mode='reflect')
            h = self.pos(self.embed(x).transpose(1, 2))
            h = self.encoder(h)
            y = self.unembed(h)
            B, P, _ = y.shape
            y = y.view(B, P, self.patch, N_SRC).permute(0, 3, 1, 2).reshape(B, N_SRC, P * self.patch)
            return y[..., :L]

    cfg = SimpleNamespace(patch=32, d_model=128, n_heads=4, n_layers=4, d_ff=256, dropout=0.1)
    old = NotebookPatchFormer(cfg).eval()
    new = build_model(ModelConfig()).eval()
    new.load_state_dict(old.state_dict(), strict=True)
    x = torch.randn(2, 1, 8401)
    with torch.no_grad():
        assert torch.equal(old(x), new(x))

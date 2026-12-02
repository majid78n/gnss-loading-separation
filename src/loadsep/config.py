"""Configuration: one YAML file per experiment, read into dataclasses.

Every default below is the value used for the thesis run `patchformer_land_4src_direct_noise_8k2k`
(thesis Table B.1); `configs/closed_loop_thesis.yaml` spells them out explicitly.
Unknown keys raise an error, so a typo in a config file cannot be silently ignored.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    data_dir: str = "data/grids"                 #: folder with the four daily grids
    files: dict = field(default_factory=lambda: {  #: source -> NetCDF file name inside data_dir
        "NTAL": "NTAL_1deg.nc", "NTOL": "NTOL_1deg.nc", "HYDL": "HYDL_1deg.nc",
        "Noise": "Noise_1deg.nc"})
    variable: str = "up"                         #: variable name (the noise file may use "noise")
    read_block_days: int = 512                   #: time block for reading (memory)


@dataclass
class SplitConfig:
    n_sampled: int = 10000   #: candidate cells drawn for training + validation
    n_train: int = 8000      #: of the sampled cells
    n_val: int = 2000        #: of the sampled cells; all other candidates are the test set


@dataclass
class ModelConfig:
    patch: int = 32
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int = 256
    dropout: float = 0.1
    max_patches: int = 4096  #: length of the positional-encoding table (must stay 4096 for the thesis checkpoint)


@dataclass
class LossConfig:
    w_src: list = field(default_factory=lambda: [1.0, 2.0, 1.0, 0.2])  #: NTAL, NTOL, HYDL, Noise
    w_recon: float = 0.5


@dataclass
class TrainConfig:
    epochs: int = 220
    patience: int = 40
    batch: int = 16
    lr: float = 1e-3
    eval_batch: int = 64
    seed: int = 0
    deterministic: bool = False   #: True -> torch.use_deterministic_algorithms (slower; not used in the thesis)
    device: str = "auto"          #: "auto", "cuda" or "cpu"
    log_every: int = 5


@dataclass
class EvalConfig:
    chunk: int = 512              #: cells per evaluation chunk


@dataclass
class ExperimentConfig:
    name: str = "patchformer_land_4src_direct_noise_8k2k"
    out_dir: str = "runs"
    data: DataConfig = field(default_factory=DataConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    @property
    def run_dir(self) -> Path:
        return Path(self.out_dir) / self.name

    def to_dict(self) -> dict:
        return asdict(self)


def _build(cls, values: dict[str, Any] | None):
    values = dict(values or {})
    known = {f.name: f for f in fields(cls)}
    unknown = set(values) - set(known)
    if unknown:
        raise ValueError(f"unknown key(s) for {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    for name, f in known.items():
        if name not in values:
            continue
        default = f.default_factory() if callable(f.default_factory) else f.default  # type: ignore[misc]
        kwargs[name] = _build(type(default), values[name]) if is_dataclass(default) else values[name]
    return cls(**kwargs)


def load_config(path: str | Path) -> ExperimentConfig:
    """Read a YAML experiment configuration; missing keys take the thesis defaults."""
    with open(path, encoding="utf-8") as fh:
        return _build(ExperimentConfig, yaml.safe_load(fh) or {})


def save_config(cfg: ExperimentConfig, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg.to_dict(), fh, sort_keys=False)

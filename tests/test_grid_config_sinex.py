from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from loadsep.config import ExperimentConfig, load_config
from loadsep.data.grid_prep import conservative_2x2, daily_mean
from loadsep.io.sinex import discontinuity_steps

ROOT = Path(__file__).resolve().parents[1]


def test_thesis_config_equals_defaults():
    cfg = load_config(ROOT / "configs" / "closed_loop_thesis.yaml")
    d = ExperimentConfig()
    assert cfg.model == d.model and cfg.loss == d.loss and cfg.split == d.split
    assert cfg.train.epochs == 220 and cfg.train.batch == 16 and cfg.train.lr == 1e-3 and cfg.train.seed == 0


def test_unknown_key_is_an_error(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("train: {epoch: 3}\n")
    with pytest.raises(ValueError):
        load_config(p)


def test_daily_mean():
    a = np.arange(16, dtype=float).reshape(16, 1, 1)
    np.testing.assert_allclose(daily_mean(a, 8)[:, 0, 0], [3.5, 11.5])


def test_conservative_2x2_weights():
    lat = np.array([60.25, 59.75])
    w2 = np.cos(np.deg2rad(lat)).reshape(1, 2)
    blk = np.zeros((1, 1, 2, 1, 2)); blk[0, 0, 0] = 1.0     # value 1 in the northern row, 0 in the southern row
    v = conservative_2x2(blk, w2)[0, 0, 0]
    np.testing.assert_allclose(v, w2[0, 0] / w2.sum())
    np.testing.assert_allclose(conservative_2x2(np.ones((2, 1, 2, 1, 2)), w2), 1.0)


def test_discontinuity_parser(tmp_path):
    # SINEX discontinuity lines: station in cols 2-5, type 'P' in col 15, start epoch YY:DOY:SECOD in cols 17-28.
    body = ("+SOLUTION/DISCONTINUITY\n"
            " ABCD  A    1 P 00:000:00000 05:100:00000 P - antenna change\n"
            " ABCD  A    2 P 05:100:00000 00:000:00000 P - antenna change\n"
            " ABCD  A    1 V 00:000:00000 00:000:00000 V - velocity\n"
            "-SOLUTION/DISCONTINUITY\n")
    f = tmp_path / "d.snx"; f.write_text(body)
    st = discontinuity_steps(f)
    assert st == {"ABCD": [pd.Timestamp("2005-04-10")]}

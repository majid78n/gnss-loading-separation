from pathlib import Path

import numpy as np
import pandas as pd

from loadsep.data.dataset import normalize, split_cells

ROOT = Path(__file__).resolve().parents[1]


def test_split_reproduces_thesis_cell_split():
    """The split depends only on the number of candidates and the seed. With the thesis values it must give
    exactly the published tables/cell_split.csv (rows are in candidate order)."""
    ref = pd.read_csv(ROOT / "results" / "final_run" / "tables" / "cell_split.csv")
    ids = split_cells(len(ref), 10000, 8000, 2000, seed=0)
    lab = np.full(len(ref), "test", dtype=object)
    lab[ids["train"]], lab[ids["val"]] = "train", "val"
    assert (lab == ref["split"].to_numpy()).all()
    assert {k: len(v) for k, v in ids.items()} == {"train": 8000, "val": 2000, "test": 11535}


def test_split_is_deterministic_and_disjoint():
    a, b = split_cells(500, 100, 80, 20, seed=3), split_cells(500, 100, 80, 20, seed=3)
    for k in a:
        assert np.array_equal(a[k], b[k])
    assert not set(a["train"]) & set(a["val"]) and not set(a["train"]) & set(a["test"])
    assert len(a["test"]) == 400


def test_normalize_definitions():
    rng = np.random.default_rng(1)
    tg = rng.normal(size=(5, 4, 300)) * np.array([1, 2, 3, 0.5])[None, :, None] + 7.0
    X, T, sd = normalize(tg)
    x = tg.sum(1)
    assert X.shape == (5, 1, 300) and T.shape == (5, 4, 300) and sd.shape == (5, 1)
    np.testing.assert_allclose(sd[:, 0], x.std(1) + 1e-6, rtol=1e-6)
    np.testing.assert_allclose(X[:, 0].mean(1), 0, atol=1e-5)
    # the centred references add up to the normalised input
    np.testing.assert_allclose(T.sum(1), X[:, 0], atol=1e-5)

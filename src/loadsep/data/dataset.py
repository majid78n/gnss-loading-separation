"""Closed-loop dataset: candidate cells, train/validation/test split, per-cell normalisation.

Thesis reference: Sects. 2.1 (mixture and split) and 2.3 (normalisation, Eqs. in Sect. 2.3).
Origin: training notebook, sections 4 (data) and the `normalize` / split code of section 4.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..io.grids import candidate_mask, check_same_grid, read_cells, source_paths

EPS = 1e-6  # added to the per-cell standard deviation (in the unit of the series: metres in training)


def normalize(targets: np.ndarray):
    """Per-cell normalisation of the closed loop.

    targets : (n, 4, L) source series (metres).
    The mixed synthetic observation is x = sum of the four sources. Returns
      X  (n, 1, L) float32  (x - mean_t x) / sd
      T  (n, 4, L) float32  (s_j - mean_t s_j) / sd     (references, centred, same scale as the input)
      sd (n, 1)    float32  std_t(x) + 1e-6             (population std; multiply outputs by sd to get metres)
    """
    x = targets.sum(1)
    sd = x.std(1, keepdims=True) + EPS
    xn = (x - x.mean(1, keepdims=True)) / sd
    tn = (targets - targets.mean(2, keepdims=True)) / sd[:, None]
    return xn[:, None].astype(np.float32), tn.astype(np.float32), sd.astype(np.float32)


def split_cells(n_candidates: int, n_sampled: int, n_train: int, n_val: int, seed: int = 0) -> dict:
    """Random cell split of the thesis (Sect. 2.1):
    `n_sampled` cells are drawn without replacement; a permutation of them gives `n_train` training and `n_val`
    validation cells; every other candidate is a test cell. Deterministic for a given seed.
    Returns dict split -> index array. Train and validation indices keep the drawing order of the thesis code
    (this order defines the batches); test indices are ascending."""
    if n_train + n_val > n_sampled or n_sampled > n_candidates:
        raise ValueError("need n_train + n_val <= n_sampled <= n_candidates")
    pick = np.random.default_rng(seed).choice(n_candidates, n_sampled, replace=False)
    perm = np.random.default_rng(seed).permutation(n_sampled)
    ids = {"train": pick[perm[:n_train]],
           "val": pick[perm[n_train:n_train + n_val]],
           "test": np.setdiff1d(np.arange(n_candidates), pick)}
    assert not (set(ids["train"]) & set(ids["val"])) and not (set(pick) & set(ids["test"]))
    return ids


def load_candidates(cfg, cache_dir=None, verbose: bool = True):
    """Find the candidate cells and read their four series.

    Returns dict with
      targets (n, 4, L) float32 metres, lat (n,), lon (n,), li, lj (grid indices).
    If `cache_dir` is given, the arrays are cached there (candidates_targets.npy + candidates_meta.json) and
    reused when the source file names are unchanged (same behaviour as the thesis notebook)."""
    paths = source_paths(cfg.data)
    lat_grid, lon_grid = check_same_grid(paths)
    tag = "|".join(Path(p).name for p in paths.values())
    if cache_dir is not None:
        cache_dir = Path(cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
        npy, meta_f = cache_dir / "candidates_targets.npy", cache_dir / "candidates_meta.json"
        meta = json.loads(meta_f.read_text()) if meta_f.exists() else {}
        if npy.exists() and meta.get("src_files") == tag:
            li, lj = np.array(meta["lat_idx"]), np.array(meta["lon_idx"])
            targets = np.load(npy)
            if verbose:
                print(f"[data] loaded cache {targets.shape}")
            return dict(targets=targets, li=li, lj=lj, lat=lat_grid[li], lon=lon_grid[lj])
    li, lj = np.where(candidate_mask(paths, cfg.data.variable))
    if verbose:
        print(f"[data] {len(li)} cells pass the availability mask")
    targets = read_cells(paths, li, lj, cfg.data.variable, cfg.data.read_block_days, verbose)
    ok = np.isfinite(targets).all(axis=(1, 2))
    if not ok.all():
        if verbose:
            print(f"[data] removing {np.sum(~ok)} cells with non-finite values")
        targets, li, lj = targets[ok], li[ok], lj[ok]
    if cache_dir is not None:
        np.save(npy, targets)
        meta_f.write_text(json.dumps({"src_files": tag, "lat_idx": li.tolist(), "lon_idx": lj.tolist()}))
    return dict(targets=targets, li=li, lj=lj, lat=lat_grid[li], lon=lon_grid[lj])

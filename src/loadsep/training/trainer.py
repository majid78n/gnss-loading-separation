"""Training of the PatchFormer on the closed-loop dataset (thesis Sect. 2.3.3).

Origin: training notebook, sections 4 (split, normalisation), 6 (loss) and 7 (training loop). The order of random
draws is the same as in the notebook: numpy default_rng(seed) for the split, torch.manual_seed(seed) immediately
before the model is built, numpy default_rng(seed) for the batch order. Bitwise-identical weights are still not
guaranteed on GPU (non-deterministic cuDNN kernels) unless `train.deterministic: true`.

Outputs in <out_dir>/<name>/:
    best_<name>.pt          state_dict of the epoch with the lowest validation loss
    losses.csv              one row per epoch (same columns as the thesis run)
    tables/cell_split.csv   lat, lon, split of every candidate cell
    run_summary.json        split sizes, best epoch, lambda_c, number of parameters
    config.yaml             the configuration actually used
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..config import ExperimentConfig, save_config
from ..constants import SOURCES
from ..data.dataset import load_candidates, normalize, split_cells
from ..model.patchformer import build_model, count_parameters
from .loss import SeparationLoss, loss_terms, variance_weights


def resolve_device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def batches(p, bs, rng=None):
    """Shuffled full batches when rng is given (training), otherwise all indices in order."""
    p = rng.permutation(p) if rng is not None else p
    stop = len(p) - len(p) % bs if rng is not None else len(p)
    for i in range(0, stop, bs):
        yield p[i:i + bs]


def prepare(cfg: ExperimentConfig, verbose: bool = True) -> dict:
    """Candidates, split and normalised train/val arrays (shared by training and evaluation)."""
    run = cfg.run_dir
    (run / "tables").mkdir(parents=True, exist_ok=True)
    cand = load_candidates(cfg, cache_dir=Path(cfg.out_dir) / "cache", verbose=verbose)
    n_cand = len(cand["li"])
    ids = split_cells(n_cand, cfg.split.n_sampled, cfg.split.n_train, cfg.split.n_val, cfg.train.seed)
    split_of = np.full(n_cand, "test", dtype=object)
    split_of[ids["train"]], split_of[ids["val"]] = "train", "val"
    pd.DataFrame({"lat": cand["lat"], "lon": cand["lon"], "split": split_of}).to_csv(
        run / "tables" / "cell_split.csv", index=False)
    if verbose:
        print({k: len(v) for k, v in ids.items()})
    return dict(cand=cand, ids=ids, split_of=split_of)


@torch.no_grad()
def evaluate_loss(model, X, T, idx, loss: SeparationLoss, bs: int, device: str) -> dict:
    model.eval()
    acc, n = None, 0
    for p in batches(idx, bs):
        x, t = torch.from_numpy(X[p]).to(device), torch.from_numpy(T[p]).to(device)
        terms = loss_terms(model(x), t, x)
        acc = {k: v * len(p) + (acc[k] if acc else 0) for k, v in terms.items()}
        n += len(p)
    t = {k: v / n for k, v in acc.items()}
    return dict(total=float(loss.total(t)), corrmean=float(t["corr"].mean()), recon=float(t["recon"]),
                mse=(t["mse"] * loss.w_var * loss.w_src).cpu().numpy(), corrloss=(1 - t["corr"]).cpu().numpy())


def train(cfg: ExperimentConfig, verbose: bool = True) -> Path:
    """Run the full training; returns the checkpoint path."""
    device = resolve_device(cfg.train.device)
    if cfg.train.deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    run = cfg.run_dir
    run.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run / "config.yaml")
    prep = prepare(cfg, verbose)
    ids, targets = prep["ids"], prep["cand"]["targets"]

    tv = np.concatenate([ids["train"], ids["val"]])
    X, T, _ = normalize(targets[tv])
    pos = {"train": np.arange(cfg.split.n_train), "val": cfg.split.n_train + np.arange(cfg.split.n_val)}
    lam = variance_weights(T[pos["train"]])
    loss = SeparationLoss(lam, cfg.loss.w_src, cfg.loss.w_recon, device)
    if verbose:
        print("lambda_c:", dict(zip(SOURCES, np.round(lam, 3))))

    torch.manual_seed(cfg.train.seed)
    rng = np.random.default_rng(cfg.train.seed)
    model = build_model(cfg.model).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.train.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.train.epochs)
    ckpt = run / f"best_{cfg.name}.pt"
    history, best, best_ep = [], float("inf"), 0
    for ep in range(1, cfg.train.epochs + 1):
        model.train(); t0 = time.time()
        for p in batches(pos["train"], cfg.train.batch, rng):
            x, t = torch.from_numpy(X[p]).to(device), torch.from_numpy(T[p]).to(device)
            value = loss(model(x), t, x)
            opt.zero_grad(); value.backward(); opt.step()
        lr = opt.param_groups[0]["lr"]; sched.step()
        tr = evaluate_loss(model, X, T, pos["train"], loss, cfg.train.eval_batch, device)
        va = evaluate_loss(model, X, T, pos["val"], loss, cfg.train.eval_batch, device)
        row = dict(epoch=ep, lr=lr, seconds=time.time() - t0)
        for split, m in (("train", tr), ("val", va)):
            row.update({f"{split}_{k}": m[k] for k in ("total", "corrmean", "recon")})
            row.update({f"{split}_mse_{s}": m["mse"][j] for j, s in enumerate(SOURCES)})
            row.update({f"{split}_corr_{s}": m["corrloss"][j] for j, s in enumerate(SOURCES)})
        history.append(row)
        pd.DataFrame(history).to_csv(run / "losses.csv", index=False)
        if verbose and (ep == 1 or ep % cfg.train.log_every == 0):
            print(f"[ep {ep:03d}] loss {tr['total']:.4f} / {va['total']:.4f}   "
                  f"corr {tr['corrmean']:.3f} / {va['corrmean']:.3f}   ({row['seconds']:.0f} s)", flush=True)
        if va["total"] < best:
            best, best_ep = va["total"], ep
            torch.save(model.state_dict(), ckpt)
        if ep - best_ep >= cfg.train.patience:
            if verbose:
                print(f"[stop] early stopping at epoch {ep}")
            break
    hist = pd.DataFrame(history)
    summary = dict(n_candidates=len(prep["split_of"]), n_train=len(ids["train"]),
                   n_val=len(ids["val"]), n_test=len(ids["test"]), best_epoch=int(best_ep),
                   epochs_run=len(hist), early_stopping_triggered=bool(len(hist) < cfg.train.epochs),
                   train_loss_at_best=float(hist.loc[hist.epoch == best_ep, "train_total"].iloc[0]),
                   val_loss_at_best=float(best), lambda_c=dict(zip(SOURCES, map(float, lam))),
                   n_parameters=int(count_parameters(model)), device=device)
    (run / "run_summary.json").write_text(json.dumps(summary, indent=2))
    if verbose:
        print(f"best validation loss {best:.4f} at epoch {best_ep} -> {ckpt}")
    return ckpt

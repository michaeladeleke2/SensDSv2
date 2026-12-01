"""Fine-tune the pretrained encoder into a gesture classifier, and evaluate it.

Recipe (the "ft" method used in all Infineon tests T1-T6):
    1. cosine head initialised to the class means of the frozen encoder features (prototypes)
    2. whole network trained with AdamW (backbone lr 3e-4, head lr 1e-3, weight decay 0.05), cosine schedule,
       batches of 32 random clips, augmentation (time roll +/-12 columns, one time band and one velocity band
       masked, gain 0.8-1.2), cross-entropy with label smoothing 0.1, 150 steps.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from .data import Dataset
from .model import GestureModel, load_encoder


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    if str(device) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def augment(x: torch.Tensor) -> torch.Tensor:
    B, _, H, W = x.shape
    s = torch.randint(-12, 13, (B,), device=x.device)                          # time roll
    idx = (torch.arange(W, device=x.device)[None] - s[:, None]) % W
    x = torch.gather(x, -1, idx[:, None, None, :].expand_as(x))
    keep = torch.ones(B, 1, H, W, device=x.device)
    for dim, maxw in ((3, 16), (2, 12)):                                       # one time band, one velocity band
        L = x.shape[dim]
        w = torch.randint(0, maxw + 1, (B,), device=x.device)
        st = (torch.rand(B, device=x.device) * (L - w)).long()
        pos = torch.arange(L, device=x.device)[None]
        band = ((pos >= st[:, None]) & (pos < (st + w)[:, None])).float()
        keep = keep * (1 - (band[:, None, :, None] if dim == 2 else band[:, None, None, :]))
    gain = torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.8, 1.2)
    return x * keep * gain


@torch.no_grad()
def predict_logits(model: GestureModel, X: torch.Tensor, batch: int = 256) -> torch.Tensor:
    model.eval()
    dev = model.device
    return torch.cat([model(X[i:i + batch].to(dev).float()).cpu() for i in range(0, len(X), batch)])


@torch.no_grad()
def _features(model: GestureModel, X: torch.Tensor, batch: int = 256) -> torch.Tensor:
    model.eval()
    dev = model.device
    return torch.cat([model.features(X[i:i + batch].to(dev).float()) for i in range(0, len(X), batch)])


def _train(model: GestureModel, ds: Dataset, steps: int, lr: float, head_lr: float, batch: int,
           weight_decay: float, label_smoothing: float, seed: int, verbose: bool) -> GestureModel:
    dev = model.device
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():                                                       # prototype init of the head
        f = F.normalize(_features(model, ds.X), dim=1)
        y = torch.as_tensor(ds.y, device=dev)
        for c in range(len(ds.class_names)):
            if (y == c).any():
                model.head.w[c] = f[y == c].mean(0)
    opt = torch.optim.AdamW([{"params": model.net.parameters(), "lr": lr},
                             {"params": model.head.parameters(), "lr": head_lr}], weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    X = ds.X.to(dev)
    ys = torch.as_tensor(ds.y, device=dev)
    for step in range(steps):
        model.train()
        b = torch.randint(0, len(ys), (min(batch, len(ys)),), generator=g).to(dev)
        loss = F.cross_entropy(model(augment(X[b].float())), ys[b], label_smoothing=label_smoothing)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if verbose and (step + 1) % max(1, steps // 5) == 0:
            print(f"  step {step + 1}/{steps} loss {loss.item():.3f}", flush=True)
    return model.eval()


def evaluate(model: GestureModel, ds: Dataset) -> dict:
    """Accuracy, per-class accuracy and confusion matrix (rows = true, columns = predicted) on a Dataset."""
    names = model.class_names
    remap = np.array([names.index(n) if n in names else -1 for n in ds.class_names])
    y = remap[ds.y]
    pred = predict_logits(model, ds.X).argmax(1).numpy()
    conf = np.zeros((len(names), len(names)), dtype=int)
    for t, p in zip(y[y >= 0], pred[y >= 0]):
        conf[t, p] += 1
    ok = pred == y
    return {"acc": float(ok[y >= 0].mean()) if (y >= 0).any() else float("nan"),
            "n": int((y >= 0).sum()),
            "per_class": {n: float(ok[y == i].mean()) for i, n in enumerate(names) if (y == i).any()},
            "confusion": conf.tolist(), "class_names": names}


def split_holdout(ds: Dataset, holdout, seed: int = 0) -> np.ndarray:
    """Boolean mask of held-out clips. holdout: float fraction (stratified per class), a function
    file_name -> bool, a boolean mask, or an index array."""
    if isinstance(holdout, float):
        rng = np.random.default_rng(seed)
        mask = np.zeros(len(ds), bool)
        for c in np.unique(ds.y):
            idx = np.flatnonzero(ds.y == c)
            n = max(1, int(round(holdout * len(idx))))
            mask[rng.choice(idx, n, replace=False)] = True
        return mask
    if callable(holdout):
        return np.array([bool(holdout(f)) for f in ds.files])
    h = np.asarray(holdout)
    if h.dtype == bool:
        return h
    mask = np.zeros(len(ds), bool)
    mask[h] = True
    return mask


def finetune(dataset: Dataset | str | Path, encoder: str | Path = "encoder", steps: int = 150, lr: float = 3e-4,
             head_lr: float = 1e-3, batch: int = 32, weight_decay: float = 0.05, label_smoothing: float = 0.1,
             device: str = "auto", seed: int = 0, val: Dataset | str | Path | None = None,
             holdout: float | Callable[[str], bool] | np.ndarray | None = None, refit: bool = True,
             out: str | Path | None = None, verbose: bool = True) -> tuple[GestureModel, dict]:
    """Fine-tune the pretrained encoder on a labelled Dataset. Returns (model, report).

    dataset: Dataset or path of a saved one (.npz from prepare_dataset(out=...) / prepare_data.py).
    encoder: folder of the pretrained encoder (this package's encoder/).
    val / holdout: optional check before the final model. val = a separate Dataset; holdout = which clips of
        `dataset` to hold out (fraction, file-name function, mask or indices). The report then holds held-out
        accuracy. With refit=True the returned model is then retrained on ALL clips (train + held-out);
        with refit=False it is the model trained without the held-out clips.
    out: if given, the final model folder is written there (model.safetensors, config.json, preprocessor_config.json).
    """
    if not isinstance(dataset, Dataset):
        dataset = Dataset.load(dataset)
    if val is not None and not isinstance(val, Dataset):
        val = Dataset.load(val)
    dev = resolve_device(device)
    hp = dict(steps=steps, lr=lr, head_lr=head_lr, batch=batch, weight_decay=weight_decay,
              label_smoothing=label_smoothing, seed=seed, verbose=verbose)
    base = load_encoder(encoder, dev)
    base.set_classes(dataset.class_names)
    report: dict = {"n_clips": len(dataset), "clips_per_class": dataset.counts(), "device": str(dev),
                    "hyperparameters": {k: v for k, v in hp.items() if k != "verbose"}}

    if val is not None or holdout is not None:
        if val is not None:
            train_ds, val_ds = dataset, val
        else:
            mask = split_holdout(dataset, holdout, seed)
            if mask.all() or not mask.any():
                raise ValueError(f"holdout selects {mask.sum()} of {len(mask)} clips; need some on each side")
            train_ds, val_ds = dataset.subset(~mask), dataset.subset(mask)
        if verbose:
            print(f"check run: train {len(train_ds)} clips, held out {len(val_ds)}", flush=True)
        m = _train(copy.deepcopy(base), train_ds, **hp)
        report["heldout"] = evaluate(m, val_ds)
        report["heldout"]["n_train"] = len(train_ds)
        if verbose:
            r = report["heldout"]
            print(f"held-out accuracy {r['acc']:.3f} on {r['n']} clips; per class " +
                  ", ".join(f"{k} {v:.2f}" for k, v in r["per_class"].items()), flush=True)
        if not refit:
            model = m
        else:
            final = Dataset.concat([train_ds, val_ds]) if val is not None else dataset
            if verbose:
                print(f"final run on all {len(final)} clips", flush=True)
            base.set_classes(final.class_names)
            model = _train(base, final, **hp)
    else:
        if verbose:
            print(f"training on {len(dataset)} clips", flush=True)
        model = _train(base, dataset, **hp)

    model.preprocessor.update({k: v for k, v in dataset.prep.items() if k != "input"})
    model.preprocessor["training_input"] = dataset.prep.get("input", "unknown")
    model.config.update({"source_encoder": str(encoder), "finetune": report})
    if out:
        from .model import save_model
        save_model(model, out)
        if verbose:
            print("saved", out, flush=True)
    return model, report

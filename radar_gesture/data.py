"""Turn clips (files on disk or arrays in memory) into a Dataset of model inputs."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import numpy as np
import torch

from .preprocess import clip_to_image


@dataclass
class Dataset:
    """X: (N, 1, 128, 128) float32 model inputs, y: (N,) int labels, class_names[y] = gesture name,
    files: source file of each clip ("" for arrays), meta: any per-clip strings you want to keep (e.g. session)."""
    X: torch.Tensor
    y: np.ndarray
    class_names: list[str]
    files: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    prep: dict = field(default_factory=dict)   # preprocessing settings used (max_speed, antenna, ...)

    def __len__(self) -> int:
        return len(self.y)

    def subset(self, mask_or_idx) -> "Dataset":
        idx = np.flatnonzero(mask_or_idx) if np.asarray(mask_or_idx).dtype == bool else np.asarray(mask_or_idx)
        return Dataset(self.X[torch.as_tensor(idx)], self.y[idx], list(self.class_names),
                       [self.files[i] for i in idx] if self.files else [],
                       {k: [v[i] for i in idx] for k, v in self.meta.items()}, dict(self.prep))

    def counts(self) -> dict:
        return {n: int((self.y == i).sum()) for i, n in enumerate(self.class_names)}

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, X=self.X.numpy().astype(np.float16), y=self.y,
                            class_names=np.array(self.class_names), files=np.array(self.files, dtype=str),
                            prep=np.array(json.dumps(self.prep)),
                            **{f"meta_{k}": np.array(v, dtype=str) for k, v in self.meta.items()})
        return path

    @staticmethod
    def load(path: str | Path) -> "Dataset":
        z = np.load(path, allow_pickle=False)
        meta = {k[5:]: z[k].tolist() for k in z.files if k.startswith("meta_")}
        return Dataset(torch.from_numpy(z["X"].astype(np.float32)), z["y"].astype(np.int64),
                       z["class_names"].tolist(), z["files"].tolist(), meta,
                       json.loads(str(z["prep"])) if "prep" in z.files else {})

    @staticmethod
    def concat(parts: list["Dataset"]) -> "Dataset":
        """Join datasets; classes are matched by name (union, in first-seen order)."""
        names: list[str] = []
        for p in parts:
            names += [n for n in p.class_names if n not in names]
        X = torch.cat([p.X for p in parts])
        y = np.concatenate([[names.index(p.class_names[i]) for i in p.y] for p in parts]).astype(np.int64)
        files = sum([p.files or [""] * len(p) for p in parts], [])
        keys = set().union(*[p.meta for p in parts])
        meta = {k: sum([list(p.meta.get(k, [""] * len(p))) for p in parts], []) for k in keys}
        return Dataset(X, y, names, files, meta, dict(parts[0].prep))


def _prep_info(input, max_speed, antenna, rdm_scale) -> dict:
    return {"input": input, "max_speed": max_speed, "antenna": antenna, "rdm_scale": rdm_scale}


def _image_from_file(path: str, **kw) -> np.ndarray:
    return clip_to_image(np.load(path), **kw)


def prepare_arrays(clips, labels, input: str = "auto", max_speed: float = 4.112, antenna: int = 0,
                   rdm_scale: str = "db", class_names: list[str] | None = None, meta: dict | None = None) -> Dataset:
    """Clips already in memory -> Dataset.

    clips: list of arrays, each one ~2 s clip: raw (F, RX, chirps, samples) or RDM (F, range, Doppler).
    labels: gesture name (str) or class index (int) per clip.
    class_names: fixes the class order (needed if labels are ints); default = sorted unique names.
    meta: optional {key: list of per-clip strings}, e.g. {"session": [...]} for holdout splits.
    """
    if len(clips) != len(labels):
        raise ValueError(f"{len(clips)} clips but {len(labels)} labels")
    kw = dict(input=input, max_speed=max_speed, antenna=antenna, rdm_scale=rdm_scale)
    X = np.stack([clip_to_image(c, **kw) for c in clips])
    if all(isinstance(l, (int, np.integer)) for l in labels):
        if class_names is None:
            raise ValueError("labels are integers: pass class_names so the model knows what each index means")
        y = np.asarray(labels, dtype=np.int64)
    else:
        class_names = class_names or sorted(set(map(str, labels)))
        y = np.array([class_names.index(str(l)) for l in labels], dtype=np.int64)
    return Dataset(torch.from_numpy(X), y, list(class_names), [""] * len(y), dict(meta or {}), _prep_info(**kw))


def prepare_dataset(data_dir: str | Path, input: str = "auto", max_speed: float = 4.112, antenna: int = 0,
                    rdm_scale: str = "db", classes: list[str] | None = None, pattern: str = "*.npy",
                    workers: int = 8, out: str | Path | None = None, verbose: bool = True) -> Dataset:
    """Folder with one sub-folder per gesture -> Dataset.

    data_dir/<gesture>/**/<pattern>: every matching .npy file (searched recursively) is one ~2 s clip.
    classes: which sub-folders to use and in which order (default: all, alphabetical).
    workers: processes used for preprocessing (0 = no multiprocessing).
    out: if given, the Dataset is also saved there (.npz) for finetune(...) / finetune.py --cache.
    """
    data_dir = Path(data_dir)
    classes = classes or sorted(p.name for p in data_dir.iterdir() if p.is_dir())
    files, y = [], []
    for i, c in enumerate(classes):
        found = sorted(str(p) for p in (data_dir / c).rglob(pattern))
        if not found:
            raise FileNotFoundError(f"no {pattern} files under {data_dir / c}")
        files += found
        y += [i] * len(found)
    kw = dict(input=input, max_speed=max_speed, antenna=antenna, rdm_scale=rdm_scale)
    if verbose:
        print(f"preparing {len(files)} clips from {data_dir} ({len(classes)} classes, input={input})", flush=True)
    if workers and workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            X = list(ex.map(partial(_image_from_file, **kw), files, chunksize=4))
    else:
        X = [_image_from_file(f, **kw) for f in files]
    rel = [str(Path(f).relative_to(data_dir)) for f in files]
    ds = Dataset(torch.from_numpy(np.stack(X)), np.asarray(y, dtype=np.int64), list(classes), rel, {}, _prep_info(**kw))
    if verbose:
        print("clips per class:", ds.counts(), flush=True)
    if out:
        ds.save(out)
        if verbose:
            print("saved", out, flush=True)
    return ds

"""Inference: one clip at a time, or frame-by-frame streaming."""
from __future__ import annotations

from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from .model import GestureModel
from .preprocess import clip_to_image, profile_to_image, raw_to_profile, rdm_to_profile, regrid


def _defaults(model: GestureModel, max_speed, antenna, rdm_scale):
    pp = model.preprocessor
    return (pp.get("max_speed", 4.112) if max_speed is None else max_speed,
            pp.get("antenna", 0) if antenna is None else antenna,
            pp.get("rdm_scale", "db") if rdm_scale is None else rdm_scale)


@torch.no_grad()
def predict_proba(model: GestureModel, images: np.ndarray | torch.Tensor) -> np.ndarray:
    """Model inputs (N, 1, 128, 128) or (1, 128, 128) -> class probabilities (N, n_classes)."""
    x = torch.as_tensor(np.asarray(images), dtype=torch.float32)
    if x.ndim == 3:
        x = x[None]
    model.eval()
    return F.softmax(model(x.to(model.device)), 1).cpu().numpy()


def predict_clip(model: GestureModel, clip: np.ndarray, input: str = "auto", max_speed: float | None = None,
                 antenna: int | None = None, rdm_scale: str | None = None, return_probs: bool = False):
    """One ~2 s clip (raw (F, RX, chirps, samples) or RDM (F, range, Doppler)) -> (label, confidence).

    max_speed / antenna / rdm_scale default to the values in the model's preprocessor_config.json.
    return_probs=True adds a {label: probability} dict as a third value.
    """
    ms, ant, sc = _defaults(model, max_speed, antenna, rdm_scale)
    p = predict_proba(model, clip_to_image(clip, input, ms, ant, sc))[0]
    i = int(p.argmax())
    out = (model.class_names[i], float(p[i]))
    return out + ({n: float(v) for n, v in zip(model.class_names, p)},) if return_probs else out


class StreamingPredictor:
    """Feed frames as they arrive; get a prediction for the last `window` frames every `hop` frames.

        sp = StreamingPredictor(model, input="raw", frame_rate=26)
        for frame in radar:                      # raw frame (RX, chirps, samples) or RDM frame (range, Doppler)
            r = sp.push(frame)
            if r: print(r["label"], r["confidence"])

    Each frame is turned into its Doppler profile on arrival (the costly FFT runs once per frame), so a
    prediction only re-normalises the window and runs the network.
    window: frames per prediction; default = 2 s at frame_rate (the clip length the model was trained on).
    hop: frames between predictions; default = window // 4 (0.5 s).
    smooth: average the probabilities of the last `smooth` predictions (1 = off).
    """

    def __init__(self, model: GestureModel, input: str = "raw", frame_rate: float = 26.0,
                 window: int | None = None, hop: int | None = None, max_speed: float | None = None,
                 antenna: int | None = None, rdm_scale: str | None = None, smooth: int = 1):
        if input not in ("raw", "rdm"):
            raise ValueError("input must be 'raw' or 'rdm'")
        self.model, self.input = model, input
        self.max_speed, self.antenna, self.rdm_scale = _defaults(model, max_speed, antenna, rdm_scale)
        self.window = window or int(round(2.0 * frame_rate))
        self.hop = hop or max(1, self.window // 4)
        self.frames: deque = deque(maxlen=self.window)
        self.recent: deque = deque(maxlen=max(1, smooth))
        self._since = 0

    def reset(self) -> None:
        self.frames.clear()
        self.recent.clear()
        self._since = 0

    def push(self, frame: np.ndarray):
        f = np.asarray(frame)
        if self.input == "raw":
            prof = raw_to_profile(f[None], self.antenna)
        else:
            prof = rdm_to_profile(f[None], self.rdm_scale)
        self.frames.append(regrid(prof, self.max_speed)[0])
        self._since += 1
        if len(self.frames) < self.window or self._since < self.hop:
            return None
        self._since = 0
        p = predict_proba(self.model, profile_to_image(np.stack(self.frames), self.max_speed))[0]
        self.recent.append(p)
        p = np.mean(self.recent, 0)
        i = int(p.argmax())
        return {"label": self.model.class_names[i], "confidence": float(p[i]),
                "probs": {n: float(v) for n, v in zip(self.model.class_names, p)}}

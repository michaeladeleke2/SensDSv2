"""
core/gesture_models.py

Models made by the Train tab: the team's Doppler SSL package (radar_gesture/,
unchanged) fine-tuned on the students' recordings. A model folder holds
model.safetensors, config.json (architectures ["GestureModel"], id2label) and
preprocessor_config.json, as the package's save_model writes them.

The Test and VEX AIM tabs load such a folder with the package's load_model and
predict with its predict_clip, on the raw frames the radar gives (antenna 0 of
the last frames, about 2 s), at the speed range of the chirp they were
recorded with. ViT folders (the starter model, models trained before) keep
their own path in those tabs.
"""

import json
import os

import numpy as np


def is_ssl_model(folder: str) -> bool:
    """True for a folder the package wrote (GestureModel)."""
    try:
        with open(os.path.join(folder, "config.json")) as f:
            return (json.load(f).get("architectures") or [None])[0] == "GestureModel"
    except Exception:
        return False


def is_ssl(model) -> bool:
    try:
        from radar_gesture import GestureModel
        return isinstance(model, GestureModel)
    except Exception:
        return False


def load_ssl(folder: str):
    """(model, id2label, classes) with the package's load_model, on the CPU."""
    from radar_gesture import load_model
    model = load_model(folder, device="cpu")
    id2label = dict(enumerate(model.class_names))
    return model, id2label, list(model.class_names)


def _clip(frames, n_frames):
    clip = np.stack([np.asarray(f) for f in list(frames)[-n_frames:]], axis=0)
    if clip.ndim == 3:                                  # (F, chirps, samples): one antenna
        clip = clip[:, np.newaxis]
    return clip


def ssl_predict(model, frames, n_frames: int, chirp_s: float | None = None) -> dict:
    """{label: probability} with the package's predict_clip (raw input)."""
    from radar_gesture import predict_clip
    from core.radar import max_speed_for
    max_speed = max_speed_for(chirp_s) if chirp_s else None    # None: the model's own
    _, _, probs = predict_clip(model, _clip(frames, n_frames), input="raw",
                               max_speed=max_speed, return_probs=True)
    return probs


def ssl_preview(frames, n_frames: int, chirp_s: float | None = None, max_speed: float = 4.112):
    """The model's input (clip_to_image) as a jet PIL image, +2.1 m/s at the top."""
    from PIL import Image
    from matplotlib import colormaps
    from radar_gesture import clip_to_image
    from core.radar import max_speed_for
    ms = max_speed_for(chirp_s) if chirp_s else max_speed
    img = clip_to_image(_clip(frames, n_frames), "raw", ms, 0)[0]
    rgb = colormaps["jet"](np.flipud(img), bytes=True)[..., :3]
    return Image.fromarray(np.ascontiguousarray(rgb), "RGB")

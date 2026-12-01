"""
core/starter_model.py

The starter model: a three-gesture model (idle, push, swipe_left) that
students can use in the Test tab and the Maze before training their own.
Since 2026-12-01 it uses the Train tab's backbone: the team's Doppler SSL
encoder fine-tuned with its recipe (Michael_v5, 142 recordings, held-out check
96.4%), a GestureModel folder exactly as the package (radar_gesture/) saves
it, which the Test tab loads with the package (core/gesture_models.py).

At 45 MB it is kept out of the git repository and published once, with the
web version of SensDS (float32, unchanged, in parts listed in a manifest). The
first time it is used it is downloaded from there, each part checked against
the manifest, and saved as an ordinary model folder:

    ~/SensDSv2_data/models/starter_ssl/

which "Load Model" can also open. A packaged app can carry the same folder as
models/starter_ssl (main.spec bundles models/), and then nothing is
downloaded. Float16 weights (the earlier ViT starters were published that way)
are widened back to float32; everything else is saved as published.
"""

import hashlib
import json
import os
import shutil
import ssl
import sys
import tempfile
import urllib.request

STARTER_URL = "https://michaeladeleke2.github.io/sensds-web/assets/models/ssl_starter/"
STARTER_NAME = "Starter model: three gestures"
FOLDER = "starter_ssl"
MODELS_ROOT = os.path.join(os.path.expanduser("~"), "SensDSv2_data", "models")
STARTER_DIR = os.path.join(MODELS_ROOT, FOLDER)
_FILES = ("config.json", "preprocessor_config.json", "model.safetensors")


def _bundled_dir() -> str:
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(base, "models", FOLDER)


def _complete(folder: str) -> bool:
    return all(os.path.isfile(os.path.join(folder, f)) for f in _FILES)


def find_starter() -> str | None:
    """The starter model folder if it is already here (bundled or downloaded)."""
    for folder in (_bundled_dir(), STARTER_DIR):
        if _complete(folder):
            return folder
    return None


def _context():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _get(url: str, progress=None, done=0, total=0, timeout=60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "SensDSv2"})
    out = bytearray()
    with urllib.request.urlopen(req, timeout=timeout, context=_context()) as r:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            out += chunk
            if progress and total:
                progress(done + len(out), total)
    return bytes(out)


def download_starter(progress=None, base_url: str = STARTER_URL, dest: str = STARTER_DIR) -> str:
    """
    Download, check and save the starter model; returns its folder.
    progress(done_bytes, total_bytes) is called as it downloads.
    """
    import numpy as np
    from safetensors.numpy import load as load_bytes, save_file

    manifest = json.loads(_get(base_url + "manifest.json"))
    weights = manifest["weights"]
    total = int(weights["bytes"])
    parts, done = [], 0
    for part in weights["parts"]:
        data = _get(base_url + part["file"], progress, done, total)
        if len(data) != part["bytes"] or hashlib.sha256(data).hexdigest() != part["sha256"]:
            raise RuntimeError(f"The starter model download was damaged ({part['file']}). Try again.")
        parts.append(data)
        done += len(data)
    blob = b"".join(parts)
    if hashlib.sha256(blob).hexdigest() != weights["sha256"]:
        raise RuntimeError("The starter model download was damaged. Try again.")

    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=".starter-", dir=os.path.dirname(dest))
    try:
        tensors = load_bytes(blob)
        if any(v.dtype == np.float16 for v in tensors.values()):
            save_file({k: v.astype(np.float32) if v.dtype == np.float16 else v for k, v in tensors.items()},
                      os.path.join(tmp, "model.safetensors"), metadata={"format": "pt"})
        else:                                   # nothing to widen: the published file, byte for byte
            with open(os.path.join(tmp, "model.safetensors"), "wb") as f:
                f.write(blob)
        for name in ("config.json", "preprocessor_config.json"):
            with open(os.path.join(tmp, name), "wb") as f:
                f.write(_get(base_url + name))
        with open(os.path.join(tmp, "starter_manifest.json"), "w") as f:
            json.dump(manifest, f, indent=2)
        if os.path.isdir(dest):
            shutil.rmtree(dest)
        os.replace(tmp, dest)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return dest
